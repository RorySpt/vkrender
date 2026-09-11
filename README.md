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
    cascade blending and texel-snapped stabilized splits**) plus **tiled point
    lights** (21 in the showcase, with physically-based falloff).
  - **Real IBL** (procedural sky → equirect → cubemap → irradiance / prefiltered
    specular / BRDF LUT) with an analytic sky backdrop.
  - **TAA** (Halton-sampled jitter, motion vectors from `prevModel`/`prevViewProj`,
    history-resampling with 3×3 neighborhood clamp, dual ping-pong buffers).
  - **SSAO** with a depth-aware bilateral blur (no silhouette halos).
  - 4× MSAA with dynamic-rendering resolve and an HDR intermediate (16-bit),
    **ACES filmic** tonemapping + exposure + a **soft-knee, down/up-sample bloom chain**
    (half / quarter / eighth resolution, composited in the post pass).
  - Bindless texture array over `VK_EXT_descriptor_indexing`.
- **GPU-driven scene**: object data in an SSBO, **compute frustum culling**, and
  `vkCmdDrawIndexedIndirectCount`. Vertices are 16-byte compressed (half positions,
  octahedral half normals, half UVs).
- **Scene**: curated material gallery with a reflective hero sculpture, animated
  orbital accents, translucent volumes, an architectural backdrop and a real
  ground plane; 7 procedural textures and an orbit camera.
- **Debug**: Dear ImGui overlay with FPS, per-pass GPU timings, pool hit rate;
  runtime shader hot-reload (edit `src/shaders/*.glsl` and save).

## Building

Requirements: CMake >= 3.28, Ninja, a Vulkan 1.3+ driver/loader.

**Windows** — clang-cl (MSVC ABI) from Visual Studio or standalone LLVM:
```bash
cmake --preset windows-clang-cl
cmake --build --preset windows-clang-cl
./build/windows-clang-cl-multi/Debug/vkengine.exe
```
The loader (`vulkan-1.lib`) and shaderc (`shaderc_combined.lib`) are taken from the
LunarG Vulkan SDK; set `VULKAN_SDK` accordingly.

**Linux** — clang + glibc:
```bash
cmake --preset linux-clang
cmake --build --preset linux-clang
./build/linux-clang-multi/Debug/vkengine
```
Requires `libvulkan-dev`, `libshaderc-dev`, and the GLFW Wayland/X11 development
packages. The CI workflow documents the Ubuntu package set.

### Dependencies

All third-party dependencies are fetched by CMake. Because plain `git clone` is
blocked on the author's network, the pinned tarballs are pre-downloaded into
`third_party/downloads/` by `scripts/download_deps.sh` and handed to FetchContent
via `file://` URLs; when the cache is absent the canonical GitHub archive URL is
used instead, so the project builds on any machine with network access.

- vulkan-headers, GLFW, VMA, glm, spdlog — FetchContent
- shaderc — Vulkan SDK (Windows) / system package (Linux)
- stb_image (vendored), Dear ImGui (vendored, pinned commit)

Downloaded archives are SHA-256 verified during configure. Debug and Release
presets are provided for both platforms.

## Testing

CPU tests do not require a Vulkan device or display:

```bash
ctest --preset windows-clang-cl
# or: ctest --preset linux-clang
```

The suite covers math, transient-alias overlap and handoffs, dependency hazards,
stable topological ordering, cycle detection, subresource range validation, the
per-use barrier decision, and the scene IR (its validation rules plus a
field-by-field equivalence check of the ported scene builders against the
handwritten ones they replaced).

For a local Vulkan/Validation Layer smoke run:

```bash
./build/windows-clang-cl-multi/Debug/vkengine.exe --smoke-test --frames 8
# Linux: ./build/linux-clang-multi/Debug/vkengine --smoke-test --frames 8
```

Pass `-DVKENGINE_ENABLE_GPU_TESTS=ON` at configure time to register the smoke
run with CTest. CI builds and runs the platform-neutral suite on Windows and
Ubuntu; GPU validation remains opt-in because hosted runners do not provide a
representative hardware driver.

The smoke command can also emit the compiled graph for regression/debugging:

```bash
vkengine --smoke-test --frames 8 --dump-render-graph render_graph.dot
```

## Installing and packaging

```bash
cmake --preset windows-clang-cl
cmake --build --preset windows-clang-cl-release
cmake --install build/windows-clang-cl-multi --config Release --prefix dist/vkengine
cpack --config build/windows-clang-cl-multi/CPackConfig.cmake -C Release
```

On Linux, use the `linux-clang-release` build preset and the
`build/linux-clang-multi` directory. Each platform uses one multi-config build
tree; build and test presets select Debug or Release. Installed executables
discover shaders and assets under `share/vkengine`, while source-tree builds
retain shader hot reload from `src/shaders`.

See [docs/architecture.md](docs/architecture.md) for queue synchronization,
Render Graph compilation, transient memory and verification details, and
[docs/scene_architecture.md](docs/scene_architecture.md) for the move from
code-defined scenes to a described, incrementally-updatable scene representation
(stage 0 of five is implemented: the engine-independent IR and its builders).

## Controls

| Input | Action |
|-------|--------|
| Left-drag | Orbit camera |
| Scroll   | Dolly in / out |
| F1       | Toggle debug overlay |
| Close    | Exit (clean teardown) |

## Known limits

- The bindless texture array holds **16** entries (`kBindlessTextureCount`); the
  scene's 7 procedural textures plus the model's textures must fit that budget,
  and the descriptor write is not bounds-checked.
- GLSL is validated at build time by the `shaders_check` target (part of `ALL`),
  and compiled at runtime by shaderc with the resulting SPIR-V cached on disk next
  to the executable.
- The pipeline cache is written next to the executable
  (`vkengine_pipelines.cache`) on clean shutdown.
- Only Windows and Linux are supported; there is no macOS/MoltenVK path.
- The Debug link can intermittently fail on Windows with `failed to load
  reference '...\shadercd.pdb'`. The Vulkan SDK's prebuilt `shaderc_combinedd.lib`
  embeds absolute PDB paths from the machine that built it, and `lld-link`
  sometimes tries to follow them. Re-running the build works; the Release
  configuration is unaffected. If it becomes persistent, add
  `/ignore:4099` to the link options (it does not reproduce reliably enough here
  to be verified as a fix).

## Stress testing

`--stress N` replaces the curated scene with N synthetic instances (plus a ground
plane) and `--stress-lights N` overrides the point-light count. Geometry is reused
so the load lands on instancing, culling, lighting and the transparent sort rather
than on vertex data. A run prints its measurements at the end:

```bash
vkengine --smoke-test --frames 300 --stress 10000 --stress-lights 64
# STAT frames=300 objects=10005 cpu_ms mean=1.177 p50=1.133 p95=1.256 max=9.861 gpu_ms=5.610
# STAT_GPU cull=0.020 cluster=0.041 shadow=... scene=... ssao=... taa=... bloom=... post=... ui=...
```

`cpu_ms` is CPU work only: the timer starts after `vkAcquireNextImageKHR`, which
blocks on the FIFO swapchain and would otherwise report the refresh interval.

Measured on an RTX 4070 Ti (Release, 200 frames, validation on), which is what the
remaining performance work should be planned against:

| objects | cpu p50 | gpu total | shadow | scene |
|---------|---------|-----------|--------|-------|
| 1005    | 0.64 ms | 4.7 ms    | 0.38   | 1.15  |
| 5005    | 0.86 ms | 6.1 ms    | —      | —     |
| 20005   | 1.67 ms | 11.6 ms   | —      | —     |
| 50005   | 3.42 ms | 28.4 ms   | 17.75  | 9.49  |

Two conclusions worth keeping: CPU work stays under a quarter of the GPU cost even
at 50000 objects, so CPU-side work (parallel command recording) is not the
constraint; and the shadow pass dominates (63% of the GPU frame at 50000 objects)
while raising the light count from 21 to 256 leaves it unchanged and only moves
`cluster` (0.008 → 0.041 ms). The cost is geometry in the cascades, not shading.

## Environment variables

Diagnostics and tuning, all read once per run unless noted. They exist to isolate
a rendering artifact or judge a tradeoff without rebuilding:

| Variable | Effect |
|----------|--------|
| `VKENGINE_LOG` | Log level: `trace`/`debug`/`info`/`warn`/`error`/`off`. Release defaults to `info`, Debug to `debug`. |
| `VKENGINE_DIAG_ORBIT` | Orbits the camera by this many radians per frame. The renderer otherwise has no autonomous camera motion, so this is how artifacts that only appear while the view moves are reproduced (and screenshotted). |
| `VKENGINE_TAA_FEEDBACK` | Overrides the static-pixel temporal feedback. `0` bypasses history entirely, which separates "the current frame is wrong" from "history accumulation is wrong". |
| `VKENGINE_NO_SSAO` | Set to anything to make the SSAO pass emit an unoccluded buffer, isolating it from the rest of the chain. |
| `VKENGINE_LOD_THRESHOLD` | Overrides the angular radius at which the reduced mesh is used. `99` forces the LOD everywhere; `0` disables it. |
| `VKENGINE_SHARPEN_MOTION` | Constant in the motion attenuation of the unsharp mask (`1.0` default, `0` disables the attenuation). |

## Layout

```
cmake/        FetchContent + compiler warnings
src/core/     Vulkan context, swapchain, renderer, frame loop
src/scene/    engine-independent scene IR + the builders that produce it
src/graph/    render graph (DAG, barriers, timestamps)
src/rhi/      transient resource pool, texture
src/backend/  pipelines, scene, model, IBL, shaderc compilation
src/passes/   nine passes (cull/cluster/shadow/scene/ssao/taa/bloom/post/ui)
src/shaders/  GLSL sources (hot-reloadable)
third_party/  vendored + cached dependencies
```

> The render core is a thin wiring layer: the render passes live under
> `src/passes/`, each owning its pipelines/descriptors/resources and sharing state
> through a `RenderState` struct routed via the graph.
>
> `src/scene/` is deliberately free of Vulkan and of the renderer's own types: it
> describes what a scene *is*, not how it is stored. It is not wired into the frame
> loop yet -- the runtime still consumes the handwritten `SceneObject` arrays, and
> `tests/test_scene_builder.cpp` is what proves the two agree (every field of every
> instance, maximum deviation 0).
