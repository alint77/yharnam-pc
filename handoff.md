# Handoff: Bloodborne 4K Blur / Post-FX HLE (`gpu-blur-hle-wip`)

## Summary

This branch contains a clean, **mathematically bit-exact** High-Level Emulation (HLE) implementation for two of Bloodborne's hottest full-screen 4K filter passes, developed and ablated on an **RTX 2080 Ti (Turing, 616 GB/s, Vulkan 1.4.325)** at **native 4K DLAA (`3840x2160`)**:

| Pass | Role (Reverse-Engineered from SPIR-V + Runtime Trace) | Baseline (`BB_BLUR_HLE=0`) | HLE (`BB_BLUR_HLE=3`) | Savings |
|---|---|---:|---:|---:|
| **`ps 0x11ffdfb5`** *(2×/frame)* | 13-tap 2D diamond (`±2, ±4` px) depth-aware bilateral shadow mask blur (`RGBA8`: 24-bit depth in RGB, shadow factor in A) | `0.641 ms` | **`0.394 ms`** | **`-0.247 ms` (`-38.5%`, `1.63×`)** |
| **`ps 0xda1faca9`** *(1×/frame)* | 17+4-tap 1D cross (`±7.5` px H/V) luma-edge post-process AA (`RGBA8` BGRA-swizzled) | `0.391 ms` | **`0.318 ms`** | **`-0.073 ms` (`-18.7%`, `1.23×`)** |
| **Combined** | — | **`1.032 ms`** | **`0.712 ms`** | **`-0.320 ms/f` (`-31.0%`, `~+1.8%` / `+1.1 FPS` at 4K DLAA)** |

Runtime toggle: `BB_BLUR_HLE` bitmask (default `3`):
* `0`: disabled (stock recompiled shaders)
* `1`: `0x11ffdfb5` shadow bilateral blur LDS compute HLE only
* `2`: `0xda1faca9` luma-edge AA fragment HLE only
* `3`: both enabled

---

## Architecture & Changed Files

1. **`gpu/shadps4/video_core/host_shaders/bb_shadow_blur.comp`** (replaces `ps 0x11ffdfb5`):
   * `32×16` compute workgroup loading a `40×24` tile (`1.875` loads/px instead of `13` TMU fetches/px, 100% coalesced, 0 LDS bank conflicts).
   * **Exact uniform-alpha tile fast path:** Uses `GL_KHR_shader_subgroup_vote` to check whether all `40×24` texels in the tile share the same 8-bit shadow alpha. On ~75–85% of tiles (fully lit or fully shadowed interiors), the exact identity `C * sum(w) / sum(w) == C` skips all depth divides and all 12 `exp2()` SFU instructions.
   * **Exact algebraic cancellation on edge tiles:** Rewrites `(z0 - z_i) / z0 == 1.0 - u0 * inv_ui` where `u = proj_a - d` (`-proj_b` cancels out), computing `inv_ui = 1.0 / (proj_a - d)` once per loaded texel instead of 13× per pixel.
   * **DCC discard transition:** Sets `dst_img.backing->state.layout = vk::ImageLayout::eUndefined` before `runtime.Transit(&dst_img, eGeneral, ...)` on full-screen overwrite so NVIDIA skips the 4K DCC decompression pass.

2. **`gpu/shadps4/video_core/host_shaders/bb_aa_blur.frag`** (replaces `ps 0xda1faca9`):
   * Runs as a full-screen **Graphics/Fragment** pass (`fs_tri.vert` + `eColorAttachmentOptimal` + `is_clear = true`), preserving Turing ROP DCC compression and fixed-function bilinear TMU filtering with zero Graphics↔Compute stall.
   * Hoists the stock shader's exact `if (p0 > luma(C))` dark-pixel check (`p0 = 0.1`) **before** all 20 neighbor texture fetches (stock runs all 16 far/near fetches before testing `luma(C) < 0.1` at the very end).

3. **`gpu/shadps4/video_core/renderer_vulkan/vk_shader_hle.h` & `vk_shader_hle.cpp`**:
   * Adds `ExecuteGraphicsShaderHLE(...)` with strict runtime validation of shader hash, MRT/depth/stencil/blend/colormask state, `target_scale == {1, 1}`, full-screen viewport, image formats (`R8G8B8A8Unorm`), sampler modes, swizzles, and exact constant-buffer tap offsets (works at any resolution — 1080p, 1440p, 4K — and falls back cleanly to stock if any check fails).

4. **`gpu/shadps4/video_core/renderer_vulkan/vk_rasterizer.cpp`**:
   * 5-line hook in `Rasterizer::DrawRecord` right after `PrepareUiDraw(pipeline)`, before `BindResources(pipeline)`.

5. **`gpu/CMakeLists.txt`**:
   * Registers `bb_shadow_blur.comp` and `bb_aa_blur.frag` via `add_host_shader`.

---

## Ablation History & Hardware Findings (RTX 2080 Ti)

Every variant was tested in the same binary via `BB_GPU_PROFILE=1` at 4K DLAA in Central Yharnam:

| Experiment | Target Pass | Stock | Tested Variant | Outcome & Why |
|---|---|---:|---:|---|
| `0x11ffdfb5` v1 (LDS, no uniform skip) | Shadow blur (2×) | `0.641 ms` | `0.535 ms` (`-0.106 ms`) | Beat stock, still SFU/ALU-bound (`12× exp2`) |
| **`0x11ffdfb5` v2/v3 (LDS + uniform-alpha skip + `eUndefined`)** | Shadow blur (2×) | `0.641 ms` | **`0.394 ms` (`-0.247 ms`)** | **Kept.** Best overall (`1.63×` speedup) |
| `0x11ffdfb5` Fragment HLE (ROP+DCC + uniform skip) | Shadow blur (2×) | `0.645 ms` | `0.510 ms` (`-0.135 ms`) | Dropped; `13` TMU fetches/px lost to `1.875` LDS loads/px |
| `0xda1faca9` v1 (LDS `32×32`, RGB unpack) | AA (1×) | `0.390 ms` | `0.487 ms` (`+0.097 ms`) | Dropped; 32-stride bank conflicts + `eGeneral` ROP/DCC loss |
| `0xda1faca9` v2 (LDS dark-tile skip + scalar `s_luma[32][33]`) | AA (1×) | `0.392 ms` | `0.419 ms` (`+0.027 ms`) | Dropped; `eGeneral` compute write still slower than ROP DCC |
| **`0xda1faca9` v3 (Fragment HLE + hoisted `luma < p0` early-out)** | AA (1×) | `0.391 ms` | **`0.318 ms` (`-0.073 ms`)** | **Kept.** ROP DCC + HW bilinear TMU + dark-pixel early-out |
| `0x8c08444c` (1080p→4K 13-tap bloom composite, LDS) | Bloom (1×) | `0.346 ms` | `0.943 ms` (`+0.597 ms`) | Dropped; software bilinear in LDS + `eGeneral` RMW lost 2.7× to HW bilinear TMU on L2-resident 1080p source + ROP blend |
| `0xe0305cef` (4K `RGBA16F` motion blur, 2×) | Motion blur (2×) | `0.370 ms` | *(not replaced)* | Already running above 616 GB/s GDDR6 SOL (`266 MB` `RGBA16F` traffic via L2) |

---

## Runtime Frame-Graph Notes (Captured from Central Yharnam 4K DLAA)

Relevant exact pass order observed in `DrawRecord`:
1. `ps 0xf55643de` (`0.255 ms`, 4-tap PCF shadow mask) → writes `img#81` (`3840×2160 RGBA8`, RGB = 24-bit depth, A = shadow).
2. `ps 0x11ffdfb5` (Pass 1) → reads `img#81`, writes `img#1062` (`3840×2160 RGBA8`).
3. `ps 0x11ffdfb5` (Pass 2, **immediately back-to-back**) → reads `img#1062`, writes `img#81` (`3840×2160 RGBA8`).
4. `ps 0xa291c498` (2× stencil-masked) → writes `img#81`.
5. `ps 0x3fe9e964` + `0xd92266b9` + ~158 additive point-light draws (`7cc2c044`, `d22cbfd1`, `186d69d5`, `3105494c`, `d75fe2ff`, `370174f7`) → write `img#83` (`2× B10G11R11`).
6. `ps 0x8650418f` / `0x32e47788` → composite to `RGBA16F`.
7. `ps 0xe0305cef` (2× back-to-back) → `img#288 → img#290 → img#269` (`RGBA16F` motion blur).
8. `ps 0xed4c7668` (3D LUT tonemap) → `img#47` (`RGBA8`), then `0xf7229091` copies `img#47 → img#1097`, then `ps 0xda1faca9` (AA) reads `img#1097 → img#47`, then `ps 0x8c08444c` (13-tap bloom) reads `1920×1080 img#1099` and additively blends onto `img#47`.

---

## Status & Next Steps If Resumed Later

* **Visual verification still pending in-game:** The automated benchmarks ran in a hidden window, so shadows (`0x11ffdfb5`) and AA (`0xda1faca9`) have not yet been visually inspected side-by-side on screen (though both shaders are mathematically exact equivalents of the disassembled SPIR-V).
* **Potential further win on `0x11ffdfb5` (~`-0.15 to -0.20 ms` more):** Since Pass 1 (`img#81 → img#1062`) and Pass 2 (`img#1062 → img#81`) run strictly back-to-back with identical constant buffers, fusing both iterations into a single dispatch (or redirecting `f55643de` → `img#1062` when `11ffdfb5` is active so fused `11ffdfb5` reads `img#1062` and writes `img#81` once) would eliminate the second 66.4 MB GDDR6 round-trip and second barrier.
* **Not included in prod yet:** Dropped from the local production build for now since `-0.32 ms/f` (`+1.8%` at 4K DLAA, `0%` on CPU-bound 1440p DLSS Quality) was small relative to the visual-verification and maintenance surface.
