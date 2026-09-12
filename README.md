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
- **Scene**: engine-independent scene description (`SceneData`: meshes, materials,
  instances, lights, motion drivers) with a JSON file format. The curated gallery
  ships as an editable `scenes/gallery.json`; `--dump-scene` exports whatever the run
  built, and `--scene` loads one back. Renderer configuration (camera, sun, shadow
  resolution, MSAA, exposure) is separate from scene content and settable from the
  command line.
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

And it can dump the shadow map (every live cascade layer, one above the other, each depth
written as its raw 32-bit pattern) for exact comparison between two runs:

```bash
vkengine --smoke-test --frames 20 --stress 50000 --dump-shadow-map map.png
```

And it can write the last rendered frame as a PNG, which is how an optimization is checked
for changing the picture rather than just the counters:

```bash
vkengine --smoke-test --frames 30 --stress 20000 --screenshot before.png
VKENGINE_NO_HIZ=1 vkengine --smoke-test --frames 30 --stress 20000 --screenshot after.png
```

Compare those with TAA history off (`VKENGINE_TAA_FEEDBACK=0`): with history on, two runs
diverge through the temporal filter and differ in pixels that neither culling nor shading
touched, which reads as "the optimization changed the image" when it did not.

The frame's picture is not the sharpest instrument for the shadow map, though: at
1280x720 a handful of wrong texels in a 2048x2048 cascade can be invisible, and the picture
is not bit-reproducible anyway (the demo's async streamed instances and its wall-clock
frame delta both vary run to run). The shadow map itself can be dumped and compared
exactly, which is what makes "the cascade rejections cost no shadow" a measurement:

```bash
vkengine --smoke-test --frames 20 --stress 50000 --dump-shadow-map on.png
VKENGINE_NO_HIZ_CASCADE=1 vkengine --smoke-test --frames 20 --stress 50000 --dump-shadow-map off.png
pwsh tools/compare_shadow_map.ps1 -Reference on.png -Test off.png
```

Each file holds the live cascade layers stacked vertically, one depth per texel written as
its raw 32-bit pattern across the four channels, so the comparison is exact and a reported
delta is a real world-space distance. Run it with `VKENGINE_FREEZE_MOTION=1` for a
reproducible scene: the same configuration then produces a byte-identical file, and turning
the cascade test off produces a byte-identical file too -- 50954 rejected casters, 0 of
12.6M shadow texels changed.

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
[docs/scene_architecture.md](docs/scene_architecture.md) for the scene
representation work (stages 0 and 1 of five are implemented: the engine-independent
IR, the runtime representation that consumes it, the JSON file format, and the
separation of renderer configuration).

## Scenes

A scene is described, not compiled in. The description (`SceneData`) holds meshes,
materials, instances, lights and motion drivers, and carries no storage policy: no
buffer offsets, no chunks, and no camera or quality settings. Two sources produce it
-- the builders behind `--stress`, and a JSON file:

```bash
# Export what the run built (the curated gallery by default) to an editable file.
vkengine --smoke-test --frames 3 --dump-scene scenes/gallery.json

# Render a scene file. The two sources are mutually exclusive.
vkengine --scene scenes/gallery.json

# Renderer configuration is separate from scene content.
vkengine --scene scenes/gallery.json --shadow-map-size 512 --samples 8 --exposure 1.2
```

Diagnostics name the field they are about, as a JSON path, so a mistake in a
hand-edited file points at the mistake rather than at the file:

```
scenes/mine.json: instances[3].mesh: mesh index 7 is out of range (3 meshes)
scenes/mine.json: materials[0].base_color_texture.pattern: 'checkerboard' is not one of
  checker, stripes, rings, noise, ground, normal_map, neutral
```

An unrecognized key is a warning rather than an error: a file that has grown a key the
engine does not know is more likely to be ahead of the engine than mistyped.

`scenes/gallery.json` is the exported curated scene. It is checked in both as a worked
example of the format and as a regression baseline: loading it produces a render graph
byte-identical to the built-in gallery.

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
# STAT_GPU cull=0.020 cluster=0.041 shadow=... scene=... depthCopy=... ssao=... taa=... bloom=... post=... ui=...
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

The run also reports what it writes and how the scene divides spatially:

```
STAT_UPLOAD bytes_per_frame=... mb_per_frame=... per_object=... static_instances=... dynamic_instances=...
STAT_CHUNKS chunks=88 grid=6x3x6 occupancy=0.81 per_chunk min=24 mean=1153.5 max=5656 dynamic=13413 histogram=[...]
STAT_CULL slots=... chunk_rejected=... sphere_rejected=... transparent=... frustum_passed=... emitted=... occluded=... hiz_rejected=...   (VKENGINE_CULL_STATS)
STAT_CULL_CASCADE view=1..3 slots=... frustum_passed=... emitted=... hiz_rejected=...                                                            (VKENGINE_CULL_STATS)
STAT_HIZ validated=... false_rejects=... false_rejects_unmoved=...                                                                        (VKENGINE_HIZ_VALIDATE)
STAT_HIZ_CASCADE validated=... false_rejects=... false_rejects_unmoved=...                                                                 (VKENGINE_HIZ_VALIDATE)
```

Instance data is partitioned static-first, so only the dynamic tail is rewritten each frame -- at
50000 objects that is 9.92 MB/frame before the split and 2.38 MB after, with 40001 of the 50001
instances static. `STAT_CHUNKS` reports the spatial grid the coarse culling level uses, including the instances excluded
from it for being too large to belong to a cell (a ground plane spans the whole scene, so indexing it
would make every cell's bounds the scene's bounds).

With `VKENGINE_CULL_STATS`, a run also reports where culling actually stands (camera view, 50000
objects): the coarse level rejects 0.1%, the per-object frustum test 5.9%, and `hiz_rejected` is how
many of the survivors the Hi-Z test removed. `occluded` is the older, weaker measurement (one sample
at the bounding-sphere centre, an upper bound, rejects nothing) and stays because comparing it with
`hiz_rejected` is what shows how much of the prize the conservative test actually collects:

| Scene | `frustum_passed` | `occluded` | `hiz_rejected` | drawn (Hi-Z off -> on) | scene pass |
|---|---|---|---|---|---|
| curated demo | 45 | 8 (17.8%) | 0 | 45 -> 45 | 0.146 -> 0.147 ms |
| `--stress 5000` | 3912 | 3510 (89.7%) | 2509 (64.1%) | 3912 -> 1403 | 1.434 -> 0.859 ms |
| `--stress 20000` | 15751 | 14939 (94.8%) | 11539 (73.2%) | 15751 -> 4212 | 3.923 -> 1.940 ms |
| `--stress 50000` | 39512 | 37973 (96.1%) | 30183 (76.4%) | 39512 -> 9329 | 9.124 -> 3.923 ms |

The stress scene's numbers are its own composition, not a property of the renderer: 5% of its instances
are radius-3-to-5 opaque spheres ringing the scene centre at distance 6, and they hide most of what is
inside. That is why 1000 instances score as high as 50000. The curated demo scene is the control: a
hand-placed scene has nothing completely hidden, and Hi-Z correctly rejects nothing there, so its
picture is unchanged by construction.

The counts in both tables come from `VKENGINE_FREEZE_MOTION=1` runs, which reproduce exactly; the times
are medians of three ordinary runs with the test off and on (the stress scene's own motion is driven by
the wall clock, so it is the one input that differs between two runs of the same build).

The three shadow cascades run the same test against a pyramid built from their own shadow map layer:

| Scene | cascade 1 / 2 / 3 (`frustum_passed` -> drawn) | shadow pass (Hi-Z off -> on) | GPU frame (off -> on) |
|---|---|---|---|
| curated demo | 45 -> 45, 45 -> 45, 45 -> 45 (0%) | 0.023 -> 0.022 ms | — (too small to read) |
| `--stress 5000` | 4255 -> 3137 / 3170 / 3136 (26 / 25 / 26%) | 2.70 -> 1.35 ms | 4.48 -> 2.62 ms |
| `--stress 20000` | 17005 -> 11733 / 11856 / 11577 (31 / 30 / 32%) | 6.91 -> 5.39 ms | 11.28 -> 7.72 ms |
| `--stress 50000` | 42505 -> 25118 / 24977 / 24803 (41 / 41 / 42%) | 16.74 -> 10.67 ms | 26.49 -> 14.91 ms |

The shadow map is checked directly rather than through the picture: `--dump-shadow-map` writes the
live cascade layers out and `tools/compare_shadow_map.ps1` compares two runs texel by texel. With the
scene frozen and the camera still, the maps with and without the cascade test are byte-identical
(0 of 12582912 texels differ) -- as are two runs of the same configuration, so the comparison is not
measuring noise. With the camera orbiting at 0.004 rad/frame at 50000 objects, 50954 rejected casters
change 3 texels, by at most 0.0078 world units. See `docs/scene_architecture.md` stage 6 for the
rejection counters and for what the pixel comparison could *not* resolve.

Two conclusions worth keeping: CPU work stays under a quarter of the GPU cost even
at 50000 objects, so CPU-side work (parallel command recording) is not the
constraint; and the shadow pass dominates (63% of the GPU frame at 50000 objects)
while raising the light count from 21 to 256 leaves it unchanged and only moves
`cluster` (0.008 → 0.041 ms). The cost is geometry in the cascades, not shading -- which is
why culling casters is what moved the number.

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
| `VKENGINE_CULL_STATS` | Prints `STAT_CULL` and `STAT_CULL_CASCADE`: the reject reasons and how many instances the Hi-Z test removed, per view (the counter blocks are per view, so the camera's funnel and each cascade's are separate numbers). Waiting for the GPU before the readback is part of this: the counters live in host-visible memory, so reading them while frames are still in flight reports whichever frame happened to have finished. |
| `VKENGINE_OCCLUSION_BIAS` | The relative depth slack both occlusion tests use, as a fraction of the instance's centre distance (default `0.01`). |
| `VKENGINE_NO_HIZ` | Turns the occlusion rejection off for every view. The pyramids are still built, so a run with and without it differs in exactly one thing: whether the rejections are applied. This is how "the draw list shrank" and "the picture did not change" are measured separately. |
| `VKENGINE_NO_HIZ_CASCADE` | Turns the rejection off for the shadow cascades only, leaving the camera's exactly as it was. This is how a change in the shadow pass is attributed to the cascade test rather than to the camera's. |
| `VKENGINE_HIZ_VALIDATE` | Re-tests every rejection against the *current* frame's pyramid of the same view, with the same code the cull pass used, and prints `STAT_HIZ` / `STAT_HIZ_CASCADE` (on its own: asking for the validation and being shown nothing was a trap this used to have). A rejection the current frame says was visible is counted as a false reject, and `false_rejects_unmoved` narrows that to the instances that did not move *and* whose own footprint is not covered either; with the camera and the scene both still, both counts must be zero. It is the check that found the sampler bug and the draw-command bug in `docs/scene_architecture.md` stage 5. |
| `VKENGINE_HIZ_COUNT_ONLY` | Runs the Hi-Z test without applying it, for every view. The pyramids then contain every instance, which separates "is the test right" from "what do the rejections do to the depth they test against". |
| `VKENGINE_FREEZE_MOTION` | Skips the scene's motion drivers, so consecutive frames render identical geometry. Together with `VKENGINE_NO_JITTER` this is the only configuration in which the previous-frame comparison is exact and a non-zero false-reject count is unambiguously a defect. |
| `VKENGINE_NO_JITTER` | Pins the TAA jitter to zero, making frames' depth buffers identical. It makes TAA alias (that is what the jitter is for), so it is a diagnostic for the occlusion tests rather than a setting. |
| `VKENGINE_NO_CHUNK_CULL` | Runs the per-object test only. Comparing the emitted count against a two-level run is how the coarse level is checked for rejecting something it should not; the two agree exactly. |
| `VKENGINE_SHADOW_CASCADES` | How many cascade layers the shadow pass actually renders, out of the three the shading path assumes. Exists to split the shadow cost per cascade; the image is deliberately wrong, so the pass timing is the measurement (`3` → 17.25 ms, `1` → 5.19 ms, `0` → 0.00 ms at 50000 objects). |

## Layout

```
cmake/        FetchContent + compiler warnings
scenes/       scene files (JSON); gallery.json is the exported curated scene
src/core/     Vulkan context, swapchain, renderer, config, frame loop, screenshot (PNG)
src/scene/    scene content: engine-independent IR, builders, file format, runtime
src/graph/    render graph (DAG, barriers, timestamps)
src/rhi/      transient resource pool, texture
src/backend/  pipelines, camera, geometry+textures, model, IBL, shaderc compilation
src/passes/   twelve passes (cull/cluster/shadow/scene/depthCopy/hizBuild/ssao/taa/bloom/hizValidate/post/ui)
src/shaders/  GLSL sources (hot-reloadable)
third_party/  vendored + cached dependencies
```

> The render core is a thin wiring layer: the render passes live under
> `src/passes/`, each owning its pipelines/descriptors/resources and sharing state
> through a `RenderState` struct routed via the graph.
>
> `src/scene/` is deliberately free of Vulkan and of the renderer's own types: it
> describes what a scene *is*, not how it is stored. `SceneData` is the content,
> `SceneManager` is the runtime layout the renderer consumes (instance order
> preserved, because motion vectors and the transparent sort address instances by
> index), and the device-side mapping from a texture reference to a descriptor slot
> is injected by the renderer rather than known here.
>
> `tests/test_scene_builder.cpp` compares the ported builders against a transcription
> of the handwritten scenes they replaced -- every field of every instance and light,
> maximum deviation 0 -- because that transcription is what makes "the port changed
> nothing" a measurement rather than a claim.
