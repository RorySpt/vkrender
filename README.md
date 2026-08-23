# vkengine

A modern cross-platform Vulkan renderer built around a **render graph** that derives
dependencies between passes and inserts `VK_KHR_synchronization2` barriers
automatically. Runs on Vulkan 1.3+ (dynamic rendering, no `VkRenderPass`/subpasses).

## Features

- **Render graph**: declarative passes, automatic layout transitions + barriers
  for images **and buffers**, transient attachment pool with cross-frame reuse
  and **in-frame memory aliasing** (liveness-based packing into per-frame alias
  heaps), per-pass GPU timestamps.
- **Rendering**
  - Cook-Torrance PBR with a directional light (**3 cascades, 4-tap PCF with
    cascade blending and texel-snapped stabilized splits**) plus **5 point
    lights** (SSBO lighting loop with physically-based falloff).
  - **Real IBL** (procedural sky → equirect → cubemap → irradiance / prefiltered
    specular / BRDF LUT) with an analytic sky backdrop.
  - **TAA** (Halton-sampled jitter, motion vectors from `prevModel`/`prevViewProj`,
    history-resampling with 3×3 neighborhood clamp, dual ping-pong buffers).
  - **SSAO** with a depth-aware bilateral blur (no silhouette halos).
  - 4× MSAA with dynamic-rendering resolve and an HDR intermediate (16-bit),
    **ACES filmic** tonemapping + exposure + a **down/up-sample bloom chain**
    (half / quarter / eighth resolution, composited in the post pass).
  - Bindless texture array over `VK_EXT_descriptor_indexing`.
- **GPU-driven scene**: object data in an SSBO, **compute frustum culling**, and
  `vkCmdDrawIndexedIndirectCount`. Vertices are 16-byte compressed (half positions,
  octahedral half normals, half UVs).
- **Scene**: grid of instanced cubes + a grid of loaded glTF spheres on a ground
  plane (receives contact shadows), 5 procedural textures, orbit camera.
- **Debug**: Dear ImGui overlay with FPS, per-pass GPU timings, pool hit rate;
  runtime shader hot-reload (edit `src/shaders/*.glsl` and save).

## Building

Requirements: CMake >= 3.28, Ninja, a Vulkan 1.3+ driver/loader.

**Windows** — clang-cl (MSVC ABI) from Visual Studio or standalone LLVM:
```bash
cmake --preset windows-clang-cl
cmake --build --preset windows-clang-cl
./build/windows-clang-cl/vkengine.exe
```
The loader (`vulkan-1.lib`) and shaderc (`shaderc_combined.lib`) are taken from the
LunarG Vulkan SDK; set `VULKAN_SDK` accordingly.

**Linux** — clang + glibc:
```bash
cmake --preset linux-clang
cmake --build --preset linux-clang
./build/linux-clang/vkengine
```
Requires `libvulkan-dev`; shaderc is built from source via FetchContent.

### Dependencies

All third-party dependencies are fetched by CMake. Because plain `git clone` is
blocked on the author's network, the pinned tarballs are pre-downloaded into
`third_party/downloads/` by `scripts/download_deps.sh` and handed to FetchContent
via `file://` URLs; when the cache is absent the canonical GitHub archive URL is
used instead, so the project builds on any machine with network access.

- vulkan-headers, GLFW, VMA, glm, spdlog — FetchContent
- shaderc — Vulkan SDK (Windows) / source (Linux)
- stb_image (vendored), Dear ImGui (vendored, pinned commit)

## Controls

| Input | Action |
|-------|--------|
| Left-drag | Orbit camera |
| Scroll   | Dolly in / out |
| Close    | Exit (clean teardown) |

## Layout

```
cmake/        FetchContent + compiler warnings
src/core/     Vulkan context, swapchain, renderer, frame loop
src/graph/    render graph (DAG, barriers, timestamps)
src/rhi/      transient resource pool, texture
src/backend/  pipelines, scene, model, IBL, shaderc compilation
src/passes/   the six self-contained passes (cull/shadow/scene/taa/post/ui)
src/shaders/  GLSL sources (hot-reloadable)
third_party/  vendored + cached dependencies
```

> The render core is a thin wiring layer: the six render passes live under
> `src/passes/`, each owning its pipelines/descriptors/resources and sharing state
> through a `RenderState` struct routed via the graph.
