# vkengine

A modern cross-platform Vulkan renderer built around a **render graph** that derives
dependencies between passes and inserts `VK_KHR_synchronization2` barriers
automatically. Runs on Vulkan 1.3+ (dynamic rendering, no `VkRenderPass`/subpasses).

## Features

- **Render graph**: declarative passes, automatic layout transitions + barriers,
  transient attachment pool with cross-frame reuse, per-pass GPU timestamps.
- **Rendering**: 4x MSAA with dynamic-rendering resolve, Cook-Torrance PBR,
  directional shadow map (PCF), bindless texture array (`VK_EXT_descriptor_indexing`),
  HDR intermediate + Reinhard tonemap, post exposure.
- **Scene**: 10x10 grid of instanced cubes with per-instance transforms/materials,
  4 procedural textures, orbit camera.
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
src/rhi/      transient resource pool
src/backend/  pipelines, scene, shaderc compilation
src/shaders/  GLSL sources (hot-reloadable)
third_party/  vendored + cached dependencies
```
