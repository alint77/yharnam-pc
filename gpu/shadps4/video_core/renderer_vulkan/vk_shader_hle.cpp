// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/info.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_shader_hle.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/host_shaders/bb_aa_blur_frag.h"
#include "video_core/host_shaders/bb_shadow_blur_comp.h"
#include "video_core/host_shaders/buffer_multi_copy_comp.h"
#include "video_core/host_shaders/fs_tri_vert.h"
#include "bbport_toggles.h"
#include "video_core/renderer_vulkan/vk_gpu_profiler.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

extern std::unique_ptr<AmdGpu::Liverpool> liverpool;

namespace Vulkan {

static constexpr u64 COPY_SHADER_HASH = 0xfefebf9f;

// bbport: the copy shader runs ~57 times per frame with ~1024 small ranges each. As one
// vkCmdCopyBuffer with that many regions it cost ~37 ns of GPU time per range (~2.1 ms per
// frame) plus the recording; buffer_multi_copy.comp copies all ranges in one dispatch.
static bool MultiCopy(Rasterizer& rasterizer, const VideoCore::Buffer* src,
                      const VideoCore::Buffer* dst, std::span<const vk::BufferCopy> copies) {
    if (copies.size() < 8 || BbToggle::Disabled(BbToggle::MultiCopyShader)) {
        return false;
    }
    u64 src_min = ~0ull, src_max = 0, dst_min = ~0ull, dst_max = 0;
    for (const auto& copy : copies) {
        if ((copy.srcOffset | copy.dstOffset | copy.size) & 3) {
            return false; // dword copies only
        }
        src_min = std::min(src_min, copy.srcOffset);
        src_max = std::max(src_max, copy.srcOffset + copy.size);
        dst_min = std::min(dst_min, copy.dstOffset);
        dst_max = std::max(dst_max, copy.dstOffset + copy.size);
    }
    auto& runtime = rasterizer.GetRuntime();
    auto& scheduler = runtime.GetScheduler();
    const auto& instance = runtime.GetInstance();
    const u64 align = instance.StorageMinAlignment();
    src_min = Common::AlignDown(src_min, align);
    dst_min = Common::AlignDown(dst_min, align);

    struct Pipeline {
        vk::UniqueDescriptorSetLayout set_layout;
        vk::UniquePipelineLayout layout;
        vk::UniquePipeline pipeline;
    };
    static Pipeline pipe = [&] {
        const auto device = instance.GetDevice();
        Pipeline p;
        std::array<vk::DescriptorSetLayoutBinding, 3> bindings{};
        for (u32 i = 0; i < 3; ++i) {
            bindings[i] = {.binding = i,
                           .descriptorType = vk::DescriptorType::eStorageBuffer,
                           .descriptorCount = 1,
                           .stageFlags = vk::ShaderStageFlagBits::eCompute};
        }
        p.set_layout = Check(device.createDescriptorSetLayoutUnique({
            .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
            .bindingCount = static_cast<u32>(bindings.size()),
            .pBindings = bindings.data(),
        }));
        const vk::PushConstantRange range{.stageFlags = vk::ShaderStageFlagBits::eCompute,
                                          .offset = 0,
                                          .size = sizeof(u32)};
        p.layout = Check(device.createPipelineLayoutUnique({
            .setLayoutCount = 1,
            .pSetLayouts = &*p.set_layout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &range,
        }));
        const auto module = CompileSPV(BUFFER_MULTI_COPY_COMP, device);
        p.pipeline = Check(device.createComputePipelineUnique(
            {}, vk::ComputePipelineCreateInfo{
                    .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                              .module = module,
                              .pName = "main"},
                    .layout = *p.layout,
                }));
        device.destroyShaderModule(module);
        return p;
    }();

    // The region table goes into the stream buffer (host writes, visible at submission).
    thread_local std::vector<u32> regions;
    regions.resize(copies.size() * 4);
    for (size_t i = 0; i < copies.size(); ++i) {
        regions[i * 4 + 0] = static_cast<u32>((copies[i].srcOffset - src_min) / 4);
        regions[i * 4 + 1] = static_cast<u32>((copies[i].dstOffset - dst_min) / 4);
        regions[i * 4 + 2] = static_cast<u32>(copies[i].size / 4);
        regions[i * 4 + 3] = 0;
    }
    auto& stream = rasterizer.GetBufferCache().GetStreamBuffer();
    const u64 table_size = regions.size() * sizeof(u32);
    const u64 table_offset = stream.Copy(regions.data(), table_size, align);

    if (auto* profiler = GpuProfiler::Get()) {
        profiler->Mark(0xC0B1ull, [] { return std::string{"copy shader HLE: barrier + dispatch"}; });
    }
    scheduler.EndRendering();
    const u64 src_size = src_max - src_min, dst_size = dst_max - dst_min;
    if (runtime.IsBufferAccessed(src, src_min, src_size) ||
        runtime.IsBufferAccessed(dst, dst_min, dst_size, true)) {
        runtime.FlushBarriers();
    }
    const u32 count = static_cast<u32>(copies.size());
    scheduler.Record([src = src->Handle(), dst = dst->Handle(), table = stream.Handle(), src_min,
                      src_size, dst_min, dst_size, table_offset, table_size,
                      count](vk::CommandBuffer cmdbuf) {
        const std::array<vk::DescriptorBufferInfo, 3> infos{{
            {src, src_min, src_size},
            {dst, dst_min, dst_size},
            {table, table_offset, table_size},
        }};
        std::array<vk::WriteDescriptorSet, 3> writes{};
        for (u32 i = 0; i < 3; ++i) {
            writes[i] = {.dstBinding = i,
                         .descriptorCount = 1,
                         .descriptorType = vk::DescriptorType::eStorageBuffer,
                         .pBufferInfo = &infos[i]};
        }
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *pipe.pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipe.layout, 0, writes);
        cmdbuf.pushConstants(*pipe.layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(count),
                             &count);
        cmdbuf.dispatch(count, 1, 1);
    });
    runtime.AccessBuffer(src, src_min, src_size, vk::PipelineStageFlagBits2::eComputeShader,
                         vk::AccessFlagBits2::eShaderRead);
    runtime.AccessBuffer(dst, dst_min, dst_size, vk::PipelineStageFlagBits2::eComputeShader,
                         vk::AccessFlagBits2::eShaderWrite);
    return true;
}

static bool ExecuteCopyShaderHLE(const Shader::Info& info, const AmdGpu::ComputeProgram& cs_program,
                                 Rasterizer& rasterizer) {
    auto& runtime = rasterizer.GetRuntime();
    auto& buffer_cache = rasterizer.GetBufferCache();

    // Copy shader defines three formatted buffers as inputs: control, source, and destination.
    const auto ctl_buf_sharp = info.buffers[0].GetSharp(info);
    const auto src_buf_sharp = info.buffers[1].GetSharp(info);
    const auto dst_buf_sharp = info.buffers[2].GetSharp(info);
    const auto buf_stride = src_buf_sharp.GetStride();
    ASSERT(buf_stride == dst_buf_sharp.GetStride());

    struct CopyShaderControl {
        u32 dst_idx;
        u32 src_idx;
        u32 end;
    };
    static_assert(sizeof(CopyShaderControl) == 12);
    ASSERT(ctl_buf_sharp.GetStride() == sizeof(CopyShaderControl));
    const auto ctl_buf = reinterpret_cast<const CopyShaderControl*>(ctl_buf_sharp.base_address);

    static std::vector<vk::BufferCopy> copies;
    copies.clear();
    copies.reserve(cs_program.dim_x);

    for (u32 i = 0; i < cs_program.dim_x; i++) {
        const auto& [dst_idx, src_idx, end] = ctl_buf[i];
        const u32 local_dst_offset = dst_idx * buf_stride;
        const u32 local_src_offset = src_idx * buf_stride;
        const u32 local_size = (end + 1) * buf_stride;
        copies.emplace_back(local_src_offset, local_dst_offset, local_size);
    }

    // bbport: 64 KiB instead of 64 MiB. The copies are a few KiB spread over up to 57 MiB, and
    // each batch synchronizes (uploads, marks GPU-modified) its whole range: GPU time of the copy
    // shader 1.5 -> 0.6 ms/frame, GPU busy 85% -> 77%, frame rate no lower.
    // BB_COPY_MERGE_KB overrides it.
    static const vk::DeviceSize MaxDistanceForMerge = [] {
        const char* env = std::getenv("BB_COPY_MERGE_KB");
        return env ? vk::DeviceSize(std::strtoull(env, nullptr, 10)) * 1024 : vk::DeviceSize(64_KB);
    }();
    u32 batch_start = 0;
    u32 batch_end = 0;

    while (batch_end < copies.size()) {
        // Place first copy into the current batch
        const auto& copy = copies[batch_start];
        auto src_offset_min = copy.srcOffset;
        auto src_offset_max = copy.srcOffset + copy.size;
        auto dst_offset_min = copy.dstOffset;
        auto dst_offset_max = copy.dstOffset + copy.size;

        for (++batch_end; batch_end < copies.size(); batch_end++) {
            // Compute new src and dst bounds if we were to batch this copy
            const auto& [src_offset, dst_offset, size] = copies[batch_end];
            auto new_src_offset_min = std::min(src_offset_min, src_offset);
            auto new_src_offset_max = std::max(src_offset_max, src_offset + size);
            if (new_src_offset_max - new_src_offset_min > MaxDistanceForMerge) {
                break;
            }

            auto new_dst_offset_min = std::min(dst_offset_min, dst_offset);
            auto new_dst_offset_max = std::max(dst_offset_max, dst_offset + size);
            if (new_dst_offset_max - new_dst_offset_min > MaxDistanceForMerge) {
                break;
            }

            // We can batch this copy
            src_offset_min = new_src_offset_min;
            src_offset_max = new_src_offset_max;
            dst_offset_min = new_dst_offset_min;
            dst_offset_max = new_dst_offset_max;
        }

        // Obtain buffers for the total source and destination ranges.
        const auto [src_buf, src_buf_offset] = buffer_cache.ObtainBuffer(
            src_buf_sharp.base_address + src_offset_min, src_offset_max - src_offset_min, false);
        const auto [dst_buf, dst_buf_offset] = buffer_cache.ObtainBuffer(
            dst_buf_sharp.base_address + dst_offset_min, dst_offset_max - dst_offset_min, true);

        // Apply found buffer base.
        const auto vk_copies = std::span{copies}.subspan(batch_start, batch_end - batch_start);
        for (auto& copy : vk_copies) {
            copy.srcOffset = copy.srcOffset - src_offset_min + src_buf_offset;
            copy.dstOffset = copy.dstOffset - dst_offset_min + dst_buf_offset;
        }

        // Execute buffer copies.
        LOG_TRACE(Render_Vulkan, "HLE buffer copy: src_size = {}, dst_size = {}",
                  src_offset_max - src_offset_min, dst_offset_max - dst_offset_min);
        if (!MultiCopy(rasterizer, src_buf, dst_buf, vk_copies)) {
            runtime.CopyBuffer(src_buf, dst_buf, vk_copies);
        }
        batch_start = batch_end;
    }

    return true;
}

bool ExecuteShaderHLE(const Shader::Info& info, const AmdGpu::Regs& regs,
                      const AmdGpu::ComputeProgram& cs_program, Rasterizer& rasterizer) {
    switch (info.pgm_hash) {
    case COPY_SHADER_HASH:
        return ExecuteCopyShaderHLE(info, cs_program, rasterizer);
    default:
        return false;
    }
}

namespace {

constexpr u64 SHADOW_BLUR_PS_HASH = 0x11ffdfb5ull;
constexpr u64 AA_BLUR_PS_HASH = 0xda1faca9ull;

u32 BlurHleMask() {
    static const u32 mask = [] {
        const char* env = std::getenv("BB_BLUR_HLE");
        if (!env || !env[0]) {
            return 3u; // bit0=shadow LDS compute, bit1=AA frag, bit2=shadow frag
        }
        return static_cast<u32>(std::strtoul(env, nullptr, 0));
    }();
    return mask;
}

vk::Sampler GetClampSampler(const Instance& instance, bool linear) {
    auto create = [&](vk::Filter filter) {
        return Check(instance.GetDevice().createSamplerUnique({
            .magFilter = filter,
            .minFilter = filter,
            .mipmapMode = vk::SamplerMipmapMode::eNearest,
            .addressModeU = vk::SamplerAddressMode::eClampToEdge,
            .addressModeV = vk::SamplerAddressMode::eClampToEdge,
            .addressModeW = vk::SamplerAddressMode::eClampToEdge,
            .minLod = 0.0f,
            .maxLod = 0.0f,
        }));
    };
    static vk::UniqueSampler nearest_samp = create(vk::Filter::eNearest);
    static vk::UniqueSampler linear_samp = create(vk::Filter::eLinear);
    return linear ? *linear_samp : *nearest_samp;
}

struct SimplePipe {
    vk::UniqueDescriptorSetLayout set_layout;
    vk::UniquePipelineLayout layout;
    vk::UniquePipeline pipeline;
};

SimplePipe MakeBlurComputePipe(const Instance& instance, std::span<const u32> spv, u32 push_size) {
    const auto device = instance.GetDevice();
    SimplePipe p;
    const std::array<vk::DescriptorSetLayoutBinding, 2> bindings{{
        {.binding = 0,
         .descriptorType = vk::DescriptorType::eCombinedImageSampler,
         .descriptorCount = 1,
         .stageFlags = vk::ShaderStageFlagBits::eCompute},
        {.binding = 1,
         .descriptorType = vk::DescriptorType::eStorageImage,
         .descriptorCount = 1,
         .stageFlags = vk::ShaderStageFlagBits::eCompute},
    }};
    p.set_layout = Check(device.createDescriptorSetLayoutUnique({
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    }));
    const vk::PushConstantRange range{.stageFlags = vk::ShaderStageFlagBits::eCompute,
                                      .offset = 0,
                                      .size = push_size};
    p.layout = Check(device.createPipelineLayoutUnique({
        .setLayoutCount = 1,
        .pSetLayouts = &*p.set_layout,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges = &range,
    }));
    const auto module = CompileSPV(spv, device);
    p.pipeline = Check(device.createComputePipelineUnique(
        {}, vk::ComputePipelineCreateInfo{
                .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                          .module = module,
                          .pName = "main"},
                .layout = *p.layout,
            }));
    device.destroyShaderModule(module);
    return p;
}

SimplePipe MakeFullscreenFragPipe(const Instance& instance, std::span<const u32> frag_spv,
                                  u32 push_size) {
    const auto device = instance.GetDevice();
    SimplePipe p;
    const vk::DescriptorSetLayoutBinding binding{
        .binding = 0,
        .descriptorType = vk::DescriptorType::eCombinedImageSampler,
        .descriptorCount = 1,
        .stageFlags = vk::ShaderStageFlagBits::eFragment,
    };
    p.set_layout = Check(device.createDescriptorSetLayoutUnique({
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = 1u,
        .pBindings = &binding,
    }));
    const vk::PushConstantRange range{.stageFlags = vk::ShaderStageFlagBits::eFragment,
                                      .offset = 0,
                                      .size = push_size};
    p.layout = Check(device.createPipelineLayoutUnique({
        .setLayoutCount = 1,
        .pSetLayouts = &*p.set_layout,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges = &range,
    }));
    const auto vs_mod = CompileSPV(FS_TRI_VERT, device);
    const auto fs_mod = CompileSPV(frag_spv, device);
    const std::array<vk::PipelineShaderStageCreateInfo, 2> stages{{
        {.stage = vk::ShaderStageFlagBits::eVertex, .module = vs_mod, .pName = "main"},
        {.stage = vk::ShaderStageFlagBits::eFragment, .module = fs_mod, .pName = "main"},
    }};
    const vk::Format color_fmt = vk::Format::eR8G8B8A8Unorm;
    const vk::PipelineRenderingCreateInfo render_ci{
        .colorAttachmentCount = 1u,
        .pColorAttachmentFormats = &color_fmt,
    };
    const vk::PipelineVertexInputStateCreateInfo vertex_input{};
    const vk::PipelineInputAssemblyStateCreateInfo input_assembly{
        .topology = vk::PrimitiveTopology::eTriangleList,
    };
    const vk::PipelineViewportStateCreateInfo viewport_state{};
    const vk::PipelineRasterizationStateCreateInfo raster_state{.lineWidth = 1.0f};
    const vk::PipelineMultisampleStateCreateInfo multisample{
        .rasterizationSamples = vk::SampleCountFlagBits::e1,
    };
    const vk::PipelineColorBlendAttachmentState blend_att{
        .blendEnable = false,
        .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
    };
    const vk::PipelineColorBlendStateCreateInfo color_blend{
        .attachmentCount = 1u,
        .pAttachments = &blend_att,
    };
    const std::array<vk::DynamicState, 2> dyn_states{
        vk::DynamicState::eViewportWithCount,
        vk::DynamicState::eScissorWithCount,
    };
    const vk::PipelineDynamicStateCreateInfo dyn_ci{
        .dynamicStateCount = static_cast<u32>(dyn_states.size()),
        .pDynamicStates = dyn_states.data(),
    };
    p.pipeline = Check(device.createGraphicsPipelineUnique(
        {}, vk::GraphicsPipelineCreateInfo{
                .pNext = &render_ci,
                .stageCount = static_cast<u32>(stages.size()),
                .pStages = stages.data(),
                .pVertexInputState = &vertex_input,
                .pInputAssemblyState = &input_assembly,
                .pViewportState = &viewport_state,
                .pRasterizationState = &raster_state,
                .pMultisampleState = &multisample,
                .pColorBlendState = &color_blend,
                .pDynamicState = &dyn_ci,
                .layout = *p.layout,
            }));
    device.destroyShaderModule(vs_mod);
    device.destroyShaderModule(fs_mod);
    return p;
}

bool IsFullScreenViewport(const AmdGpu::Regs& regs, u32 w, u32 h) {
    const auto& vp = regs.viewports[0];
    const float vp_w = std::abs(vp.xscale) * 2.0f;
    const float vp_h = std::abs(vp.yscale) * 2.0f;
    return std::abs(vp_w - static_cast<float>(w)) <= 1.0f &&
           std::abs(vp_h - static_cast<float>(h)) <= 1.0f;
}

bool ExecuteShadowBlurHLE(const Shader::Info& fs, const AmdGpu::Regs& regs,
                          VideoCore::ImageId dst_id, Rasterizer& rasterizer) {
    if ((BlurHleMask() & 1u) == 0) {
        return false;
    }
    if (fs.images.size() != 1 || fs.buffers.size() != 1 || fs.samplers.size() != 1) {
        return false;
    }
    if (regs.blend_control[0].enable && !regs.color_buffers[0].info.blend_bypass) {
        return false;
    }
    const auto ts = fs.images[0].GetSharp(fs);
    if (ts.Address() == 0 || static_cast<u32>(ts.dst_sel_x) != 4 ||
        static_cast<u32>(ts.dst_sel_y) != 5 || static_cast<u32>(ts.dst_sel_z) != 6 ||
        static_cast<u32>(ts.dst_sel_w) != 7) {
        return false;
    }
    const auto ss = fs.samplers[0].GetSharp(fs);
    if (static_cast<u32>(ss.xy_mag_filter.Value()) != 0 ||
        static_cast<u32>(ss.xy_min_filter.Value()) != 0 ||
        static_cast<u32>(ss.clamp_x.Value()) != 2 || static_cast<u32>(ss.clamp_y.Value()) != 2 ||
        static_cast<u32>(ss.force_unnormalized.Value()) != 0) {
        return false;
    }

    auto& texture_cache = rasterizer.GetTextureCache();
    VideoCore::TextureCache::ImageDesc src_desc(ts, fs.images[0]);
    const auto src_id = texture_cache.FindImage(src_desc);
    if (!src_id || src_id == dst_id) {
        return false;
    }
    auto& src_img = texture_cache.GetImage(src_id);
    auto& dst_img = texture_cache.GetImage(dst_id);
    const u32 w = dst_img.info.size.width;
    const u32 h = dst_img.info.size.height;
    if (src_img.info.size.width != w || src_img.info.size.height != h ||
        src_img.info.pixel_format != vk::Format::eR8G8B8A8Unorm ||
        dst_img.info.pixel_format != vk::Format::eR8G8B8A8Unorm || src_img.info.num_samples != 1 ||
        dst_img.info.num_samples != 1 || !IsFullScreenViewport(regs, w, h)) {
        return false;
    }

    const auto bs = fs.buffers[0].GetSharp(fs);
    if (!bs.Valid() || bs.GetSize() < 52 * sizeof(float)) {
        return false;
    }
    const auto* f = reinterpret_cast<const float*>(bs.base_address);
    static constexpr std::array<std::pair<float, float>, 12> expected_offs = {{
        {0.0f, -4.0f},  {-2.0f, -2.0f}, {0.0f, -2.0f}, {2.0f, -2.0f},
        {-4.0f, 0.0f},  {-2.0f, 0.0f},  {2.0f, 0.0f},  {4.0f, 0.0f},
        {-2.0f, 2.0f},  {0.0f, 2.0f},   {2.0f, 2.0f},  {0.0f, 4.0f},
    }};
    const float fw = static_cast<float>(w);
    const float fh = static_cast<float>(h);
    struct Push {
        u32 dims[2];
        float proj_a;
        float neg_proj_b;
        float weights[12];
    } push{};
    push.dims[0] = w;
    push.dims[1] = h;
    push.proj_a = f[0];
    push.neg_proj_b = -f[1];
    if (push.neg_proj_b == 0.0f || !std::isfinite(push.proj_a) || !std::isfinite(push.neg_proj_b)) {
        return false;
    }
    for (u32 k = 0; k < 12; ++k) {
        const float px = f[4 + 4 * k + 0] * fw;
        const float py = f[4 + 4 * k + 1] * fh;
        if (std::abs(px - expected_offs[k].first) > 0.05f ||
            std::abs(py - expected_offs[k].second) > 0.05f) {
            return false;
        }
        push.weights[k] = f[4 + 4 * k + 2];
    }

    auto& runtime = rasterizer.GetRuntime();
    auto& scheduler = runtime.GetScheduler();
    const auto& instance = runtime.GetInstance();
    const vk::Sampler sampler = GetClampSampler(instance, false);

    texture_cache.UpdateImage(src_id);
    dst_img.flags |= VideoCore::ImageFlagBits::GpuModified;
    dst_img.usage.render_target = 1u;
    texture_cache.UpdateImage(dst_id);

    VideoCore::ImageViewInfo src_vi{};
    src_vi.type = AmdGpu::ImageType::Color2D;
    src_vi.format = vk::Format::eR8G8B8A8Unorm;
    src_vi.range.base = {.level = 0, .layer = 0};
    src_vi.range.extent = {.levels = 1, .layers = 1};
    src_vi.is_storage = false;
    const vk::ImageView src_view = *src_img.FindView(src_vi).image_view;

    static SimplePipe pipe = MakeBlurComputePipe(instance, BB_SHADOW_BLUR_COMP, sizeof(Push));
    VideoCore::ImageViewInfo dst_vi = src_vi;
    dst_vi.is_storage = true;
    const vk::ImageView dst_view = *dst_img.FindView(dst_vi).image_view;

    if (auto* profiler = GpuProfiler::Get()) {
        profiler->Mark(0xB101ull, [] { return std::string{"HLE shadow blur 11ffdfb5 (LDS)"}; });
    }
    scheduler.EndRendering();
    runtime.Transit(&src_img, vk::ImageLayout::eShaderReadOnlyOptimal,
                    vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    // Full-screen overwrite: discard old DCC metadata so driver skips decompress before eGeneral.
    if (dst_img.backing->subresource_states.empty() && dst_img.info.resources.levels == 1 &&
        dst_img.info.resources.layers == 1) {
        dst_img.backing->state.layout = vk::ImageLayout::eUndefined;
    }
    runtime.Transit(&dst_img, vk::ImageLayout::eGeneral,
                    vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite);
    runtime.FlushBarriers();

    const u32 gx = (w + 31u) / 32u;
    const u32 gy = (h + 15u) / 16u;
    scheduler.Record([sampler, src_view, dst_view, push, gx, gy](vk::CommandBuffer cmdbuf) {
        const vk::DescriptorImageInfo src_info{
            .sampler = sampler,
            .imageView = src_view,
            .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        };
        const vk::DescriptorImageInfo dst_info{
            .imageView = dst_view,
            .imageLayout = vk::ImageLayout::eGeneral,
        };
        const std::array<vk::WriteDescriptorSet, 2> writes{{
            {.dstBinding = 0,
             .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eCombinedImageSampler,
             .pImageInfo = &src_info},
            {.dstBinding = 1,
             .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eStorageImage,
             .pImageInfo = &dst_info},
        }};
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *pipe.pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipe.layout, 0, writes);
        cmdbuf.pushConstants(*pipe.layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push),
                             &push);
        cmdbuf.dispatch(gx, gy, 1);
    });
    return true;
}

bool ExecuteAABlurHLE(const Shader::Info& fs, const AmdGpu::Regs& regs,
                      VideoCore::ImageId dst_id, Rasterizer& rasterizer) {
    if ((BlurHleMask() & 2u) == 0) {
        return false;
    }
    if (fs.images.size() != 1 || fs.buffers.size() != 2 || fs.samplers.size() != 1) {
        return false;
    }
    if (regs.blend_control[0].enable && !regs.color_buffers[0].info.blend_bypass) {
        return false;
    }
    const auto ts = fs.images[0].GetSharp(fs);
    if (ts.Address() == 0 || static_cast<u32>(ts.dst_sel_x) != 6 ||
        static_cast<u32>(ts.dst_sel_y) != 5 || static_cast<u32>(ts.dst_sel_z) != 4) {
        return false;
    }
    const auto ss = fs.samplers[0].GetSharp(fs);
    if (static_cast<u32>(ss.xy_mag_filter.Value()) != 1 ||
        static_cast<u32>(ss.xy_min_filter.Value()) != 1 ||
        static_cast<u32>(ss.clamp_x.Value()) != 2 || static_cast<u32>(ss.clamp_y.Value()) != 2 ||
        static_cast<u32>(ss.force_unnormalized.Value()) != 0) {
        return false;
    }

    auto& texture_cache = rasterizer.GetTextureCache();
    VideoCore::TextureCache::ImageDesc src_desc(ts, fs.images[0]);
    const auto src_id = texture_cache.FindImage(src_desc);
    if (!src_id || src_id == dst_id) {
        return false;
    }
    auto& src_img = texture_cache.GetImage(src_id);
    auto& dst_img = texture_cache.GetImage(dst_id);
    const u32 w = dst_img.info.size.width;
    const u32 h = dst_img.info.size.height;
    if (src_img.info.size.width != w || src_img.info.size.height != h ||
        src_img.info.pixel_format != vk::Format::eR8G8B8A8Unorm ||
        dst_img.info.pixel_format != vk::Format::eR8G8B8A8Unorm || src_img.info.num_samples != 1 ||
        dst_img.info.num_samples != 1 || !IsFullScreenViewport(regs, w, h)) {
        return false;
    }

    const auto bs0 = fs.buffers[0].GetSharp(fs);
    const auto bs1 = fs.buffers[1].GetSharp(fs);
    if (!bs0.Valid() || bs0.GetSize() < 40 * sizeof(float) || !bs1.Valid() ||
        bs1.GetSize() < 7 * sizeof(float)) {
        return false;
    }
    const auto* f0 = reinterpret_cast<const float*>(bs0.base_address);
    const auto* f1 = reinterpret_cast<const float*>(bs1.base_address);
    static constexpr std::array<std::pair<float, float>, 20> expected_offs = {{
        {-1.5f, 0.0f}, {0.0f, -1.5f}, {1.5f, 0.0f},  {0.0f, 1.5f},
        {-7.5f, 0.0f}, {0.0f, -7.5f}, {-5.5f, 0.0f}, {0.0f, -5.5f},
        {-3.5f, 0.0f}, {0.0f, -3.5f}, {3.5f, 0.0f},  {0.0f, 3.5f},
        {5.5f, 0.0f},  {0.0f, 5.5f},  {7.5f, 0.0f},  {0.0f, 7.5f},
        {-1.0f, 0.0f}, {0.0f, -1.0f}, {1.0f, 0.0f},  {0.0f, 1.0f},
    }};
    const float fw = static_cast<float>(w);
    const float fh = static_cast<float>(h);
    for (u32 k = 0; k < 20; ++k) {
        if (std::abs(f0[2 * k + 0] * fw - expected_offs[k].first) > 0.05f ||
            std::abs(f0[2 * k + 1] * fh - expected_offs[k].second) > 0.05f) {
            return false;
        }
    }

    struct Push {
        float inv_dims[2];
        float p0;
        float p1;
        float p2;
    } push{
        .inv_dims = {1.0f / fw, 1.0f / fh},
        .p0 = f1[4],
        .p1 = f1[5],
        .p2 = f1[6],
    };

    auto& runtime = rasterizer.GetRuntime();
    auto& scheduler = runtime.GetScheduler();
    const auto& instance = runtime.GetInstance();

    static SimplePipe fpipe = MakeFullscreenFragPipe(instance, BB_AA_BLUR_FRAG, sizeof(Push));
    const vk::Sampler sampler = GetClampSampler(instance, true);

    texture_cache.UpdateImage(src_id);
    dst_img.flags |= VideoCore::ImageFlagBits::GpuModified;
    dst_img.usage.render_target = 1u;
    texture_cache.UpdateImage(dst_id);

    VideoCore::ImageViewInfo vi{};
    vi.type = AmdGpu::ImageType::Color2D;
    vi.format = vk::Format::eR8G8B8A8Unorm;
    vi.range.base = {.level = 0, .layer = 0};
    vi.range.extent = {.levels = 1, .layers = 1};
    vi.is_storage = false;
    const vk::ImageView src_view = *src_img.FindView(vi).image_view;
    const vk::ImageView dst_view = *dst_img.FindView(vi).image_view;

    if (auto* profiler = GpuProfiler::Get()) {
        profiler->Mark(0xB102ull, [] { return std::string{"HLE AA blur da1faca9 (FRAG)"}; });
    }
    scheduler.EndRendering();
    runtime.Transit(&src_img, vk::ImageLayout::eShaderReadOnlyOptimal,
                    vk::PipelineStageFlagBits2::eFragmentShader, vk::AccessFlagBits2::eShaderRead);
    if (dst_img.backing->subresource_states.empty() && dst_img.info.resources.levels == 1 &&
        dst_img.info.resources.layers == 1) {
        dst_img.backing->state.layout = vk::ImageLayout::eUndefined;
    }
    runtime.Transit(&dst_img, vk::ImageLayout::eColorAttachmentOptimal,
                    vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                    vk::AccessFlagBits2::eColorAttachmentWrite);
    runtime.FlushBarriers();

    RenderState state{};
    state.width = w;
    state.height = h;
    state.num_layers = 1;
    state.num_color_attachments = 1;
    state.color_attachments[0].image_view = dst_view;
    state.color_attachments[0].image_layout = vk::ImageLayout::eColorAttachmentOptimal;
    state.color_attachments[0].is_clear = true;
    scheduler.BeginRendering(state);

    const vk::Viewport viewport{0.0f, 0.0f, fw, fh, 0.0f, 1.0f};
    const vk::Rect2D scissor{{0, 0}, {w, h}};
    scheduler.Record([sampler, src_view, push, viewport, scissor](vk::CommandBuffer cmdbuf) {
        const vk::DescriptorImageInfo src_info{
            .sampler = sampler,
            .imageView = src_view,
            .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        };
        const vk::WriteDescriptorSet write{
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eCombinedImageSampler,
            .pImageInfo = &src_info,
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, *fpipe.pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, *fpipe.layout, 0, write);
        cmdbuf.pushConstants(*fpipe.layout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(push),
                             &push);
        cmdbuf.setViewportWithCount(viewport);
        cmdbuf.setScissorWithCount(scissor);
        cmdbuf.draw(3, 1, 0, 0);
    });
    scheduler.EndRendering();
    scheduler.GetDynamicState().Invalidate();
    return true;
}

} // namespace

bool ExecuteGraphicsShaderHLE(const GraphicsPipeline* pipeline, const AmdGpu::Regs& regs,
                              VideoCore::ImageId dst_id, const std::array<float, 2>& target_scale,
                              Rasterizer& rasterizer) {
    if (!dst_id || BlurHleMask() == 0) {
        return false;
    }
    const auto& gkey = pipeline->GetGraphicsKey();
    if (gkey.mrt_mask != 1u) {
        return false;
    }
    const auto& fs = pipeline->GetStage(Shader::SwStage::Fragment);
    const u64 ps_hash = fs.pgm_hash;
    if (ps_hash != SHADOW_BLUR_PS_HASH && ps_hash != AA_BLUR_PS_HASH) {
        return false;
    }
    if (regs.depth_control.depth_enable || regs.depth_control.stencil_enable ||
        regs.color_target_mask.GetMask(0) != 0xf || target_scale[0] != 1.0f ||
        target_scale[1] != 1.0f) {
        return false;
    }
    switch (ps_hash) {
    case SHADOW_BLUR_PS_HASH:
        return ExecuteShadowBlurHLE(fs, regs, dst_id, rasterizer);
    case AA_BLUR_PS_HASH:
        return ExecuteAABlurHLE(fs, regs, dst_id, rasterizer);
    default:
        return false;
    }
}

} // namespace Vulkan
