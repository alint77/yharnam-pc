// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include "video_core/texture_cache/types.h"

namespace AmdGpu {
struct ComputeProgram;
union Regs;
} // namespace AmdGpu

namespace Shader {
struct Info;
}

namespace Vulkan {

class GraphicsPipeline;
class Rasterizer;

/// Attempts to execute a compute shader using HLE if possible.
bool ExecuteShaderHLE(const Shader::Info& info, const AmdGpu::Regs& regs,
                      const AmdGpu::ComputeProgram& cs_program, Rasterizer& rasterizer);

/// Attempts to execute a full-screen graphics blur/post-FX pass using tiled LDS compute HLE.
bool ExecuteGraphicsShaderHLE(const GraphicsPipeline* pipeline, const AmdGpu::Regs& regs,
                              VideoCore::ImageId dst_id, const std::array<float, 2>& target_scale,
                              Rasterizer& rasterizer);

} // namespace Vulkan
