# vkengine

A modern cross-platform Vulkan renderer built around a **render graph** that derives
dependencies between passes and inserts `VK_KHR_synchronization2` barriers
automatically. Runs on Vulkan 1.3+ (dynamic rendering, no `VkRenderPass`/subpasses).

## Features

- **Render graph**: declarative passes, automatic layout transitions + barriers
  for images **and buffers**, transient attachment pool with cross-frame reuse
  and **in-frame memory aliasing** (liveness-based packing into per-frame alias
  heaps), per-pass GPU timestamps.
- **Rendering** -- two complete paths that share every pass around the shading itself,
  selected by `--render-path auto|forward|deferred` (auto reads the sample count: no
  MSAA means deferred, an explicit `--samples N` means forward):
  - **Deferred** (the auto default): a G-Buffer records base colour, the octahedral
    normal alongside roughness and metallic, and the emitter; a fullscreen resolve
    shades it, reconstructing world positions from the depth with the inverse of the
    jittered view-projection. Recorded at one sample per pixel by construction, with
    edges left to TAA.
  - **Forward**: a depth prepass, then one shaded draw per instance with MSAA.
  - Both paths run the *same* lighting code -- BRDF, cascade lookup, tiled point-light
    walk and IBL live in `lighting.glsl` and take a surface the two fill differently.
  - Cook-Torrance PBR with a directional light (**3 cascades, 4-tap PCF with
    cascade blending and texel-snapped stabilized splits**) plus **tiled point
    lights** (21 in the showcase, with physically-based falloff, and a per-tile
    fallback to testing every light when a tile has more than its list can hold).
  - **Alpha modes** (`opaque` / `mask` / `blend`) as an explicit material property, with
    the mask test running identically in the G-Buffer, the depth prepass and the shadow
    cascades -- and never writing depth or motion vectors when it blends.
  - **G-Buffer debug views** (`--debug-view base-color|normal|roughness|metallic|emission|depth|ao`)
    for looking at a buffer whose whole purpose is to be consumed unseen.
  - **Real IBL** (procedural sky → equirect → cubemap → irradiance / prefiltered
    specular / BRDF LUT) with an analytic sky backdrop.
  - **TAA** (Halton-sampled jitter, motion vectors from `prevModel`/`prevViewProj`,
    history-resampling with 3×3 neighborhood clamp, a ping-pong history pair shared by
    every frame in flight and ordered by a frame timeline semaphore -- the history must
    be the *immediate predecessor's* output, see docs/architecture.md).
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
  runtime shader hot-reload (edit `shaders/*.glsl` and save).

## Building

Requirements: CMake >= 3.28, Ninja, a Vulkan 1.3+ driver, **clang/clang-cl 22**, and
[vcpkg](https://github.com/microsoft/vcpkg) for the one-time dependency build.

The compiler version is a requirement rather than a preference: the tree is formatted with
**clang-format 22**, whose output differs between majors (22 indents inner namespaces and
collapses short functions that 18 leaves alone), so a check run with another version reports
diffs on every file. CI installs `clang-format==22.1.3` and fails if the version it gets is
not 22.x. The measurements and reference dumps in this repository were produced with LLVM
22.1.3.

### Third-party dependencies

vkengine does not acquire its dependencies. They are built once, before the engine,
into a tree the engine only reads:

```bash
setup.bat          # Windows
sh setup.sh        # Linux, macOS
```

Both are wrappers around `third_party/build.py`, which holds the whole of the work; they
only locate a Python 3.8+ interpreter. Invoke the shell one as `sh setup.sh`
rather than `./setup.sh`: the executable bit does not survive a checkout made on Windows.

That writes `binaries/third_party/<platform>/<configure>/<package>/`, where each
package holds its own `include/`, `lib/`, `bin/` and `license/`, and `debug` and
`release` are siblings rather than nested subdirectories. `cmake/deps.cmake`
consumes that tree and nothing else: there is no FetchContent step, no
`find_package` reaching into a package manager's toolchain, and no system package
for anything the engine links.

The separation is the point. Acquiring a dependency set and building the engine have
different cadences — the set changes when a library is upgraded, the engine changes
every commit. Running one inside the other makes every configure pay for a
dependency solve, puts a package manager in the critical path of a build, and turns
the compiler used for third-party code into a property of the engine's own
configuration.

The script drives **vcpkg**, which is therefore required to produce the tree and
never required to build the engine. `third_party/vcpkg.json` names the set, and
`third_party/vcpkg-overlays/` holds the ports that need a local fix — each with the
reason recorded next to it.

Adding a dependency is five steps, and two of them are one line each —
[docs/adding_dependencies.md](docs/adding_dependencies.md).

**Windows** — clang-cl (MSVC ABI) from Visual Studio or standalone LLVM:
```bash
setup.bat
cmake --preset windows-clang-cl
cmake --build --preset windows-clang-cl
./binaries/windows-x64/debug/vkengine.exe
```

**Linux** — clang + glibc:
```bash
sh setup.sh
cmake --preset linux-clang
cmake --build --preset linux-clang
./binaries/linux-x64/debug/vkengine
```
On Linux, vcpkg needs `curl`, `zip`, `unzip`, `tar`, `git` and `pkg-config` to fetch
and build the set; the CI workflow documents the exact package list.

## Testing

CPU tests do not require a Vulkan device or display:

```bash
ctest --preset windows-clang-cl
# or: ctest --preset linux-clang
```

The suite also covers the render-path rules (`render_config`: which path a request resolves to,
when a request is refused, and how a material's alpha mode is decided) -- branches that only run
on hardware that cannot do something are the ones a GPU test cannot reach.

The rest covers math, transient-alias overlap and handoffs, dependency hazards,
stable topological ordering, cycle detection, subresource range validation, the
per-use barrier decision, and the scene IR (its validation rules plus a
field-by-field equivalence check of the ported scene builders against the
handwritten ones they replaced).

For a local Vulkan/Validation Layer smoke run:

```bash
./binaries/windows-x64/debug/vkengine.exe --smoke-test --frames 8
# Linux: ./binaries/linux-x64/debug/vkengine --smoke-test --frames 8
```

The two render paths are one flag apart, and the scene built for comparing them is one more:

```bash
# Deferred: a G-Buffer pass, then a fullscreen resolve (auto's default at one sample)
vkengine --smoke-test --hybrid-scene --frames 8 --render-path deferred --screenshot deferred.png
# Forward at 4x MSAA: depth prepass, then one shaded draw per instance
vkengine --smoke-test --hybrid-scene --frames 8 --render-path forward --samples 4 --screenshot forward.png
```

`--hybrid-scene` is the small composition that exercises the paths' decisions rather than
their throughput: a masked material, a blended panel over both an opaque and a masked surface,
an emitter, a non-uniformly scaled instance carrying a normal map, and four overlapping point
lights. Its G-Buffer channels can be inspected directly, which is the only way to look at a
buffer whose purpose is to be consumed unseen:

```bash
vkengine --smoke-test --hybrid-scene --frames 4 --debug-view normal --screenshot normal.png
```

Pass `-DVKENGINE_ENABLE_GPU_TESTS=ON` at configure time to register the tests that need a
Vulkan device and a display server -- the validation smoke run, the three culling checks, the
motion-vector check and the dump check below. They return CTest's skip code rather than
failing on a machine where the engine cannot start at all. CI builds and runs the
platform-neutral suite on Windows and Ubuntu; GPU validation remains opt-in because hosted
runners do not provide a representative hardware driver. The flag is a cache variable, so a
reconfigure from the preset (which sets it to `OFF`) turns them off again: pass it every time.

The five checks run the engine binary and assert on what it reports, because what they check
only exists after a frame has been rendered:

| Test | What it asserts |
|---|---|
| `cull_slots` | Three runs that end on three different frame slots decide the same number of instances, and in a frozen scene each slot applies exactly what it decided. This is the regression for the seeding defect in `docs/scene_architecture.md` stage 8 (one slot out of three certified spheres inflated by the distance to the world origin): the rendered image was byte-identical, so no comparison of pictures could see it, and only the per-frame counters could. |
| `cull_guard` | With the certified region reduced to the instance's own sphere (`VKENGINE_HIZ_MOTION_MARGIN=0`) the cull pass withholds decisions instead of applying them -- the branch that runs in no other configuration -- and with the scene frozen it withholds nothing. |
| `cull_ground_truth` | Four configurations -- nothing moving; instances frozen with the camera orbiting; both moving; and the guard-firing case above -- rendered with the decisions and without them, are identical in the depth buffer and the shadow map: 0 of 921600 and 0 of 12582912 texels. Plus the control that a comparison which cannot fail is worthless: 50000 instances against 1000 differ by millions of bytes. And the transparent list's own comparison: both switches act, depth and shadow stay byte-identical, and the colour moves no more than the LSB-level differences that the culling already produces (it prints both numbers). And one section that is an equality rather than a bound: at 1000 instances, with the draw order fixed, the culling removes 439 opaque and 67 transparent instances and moves **0** bytes of colour, depth or shadow. |
| `motion_vectors` | The same defect seen through the *other* reader of the previous transform: `--dump-velocity` in a frozen scene must be at the sky's reprojection noise (4.4e-06 in UV units, identical across all three slots) and must show motion when the scene moves. With the seeding defect back in place, one slot reports 1.30 -- a screen width of motion in a scene where nothing moves -- while the other two stay at 4.4e-06. |
| `dump_flags` | Every dump switch, run once, with the validation verdict required to pass: a dump copied out of an image without the usage flag it needs is a spec violation the driver usually hides. Two of the four had exactly that (`--dump-hiz` since stage 8, `--dump-velocity` in its first version), and nothing had been reading those runs' verdicts. |

Reverting the seeding fix makes `cull_slots` fail (`decided` 2964 / 11540 / 11540 across the
slots) and `motion_vectors` fail (1.30 against 4.4e-06), while `cull_ground_truth` still passes
on all four configurations -- measured, not assumed, and the clearest statement of why these
needed tests of their own.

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

The picture is not the sharpest instrument for the shadow map, though: at 1280x720 a handful
of wrong texels in a 2048x2048 cascade can be invisible. The depth buffer and the shadow map
themselves can be dumped and compared exactly, which is what makes "the culling cost no
geometry" a measurement rather than an impression:

```bash
VKENGINE_FIXED_TIMESTEP=0.0166667 vkengine --smoke-test --frames 20 --stress 50000 \
    --dump-depth depth_on.png --dump-shadow-map shadow_on.png
VKENGINE_FIXED_TIMESTEP=0.0166667 VKENGINE_NO_HIZ=1 vkengine --smoke-test --frames 20 \
    --stress 50000 --dump-depth depth_off.png --dump-shadow-map shadow_off.png
pwsh tools/compare_dump.ps1 -Reference depth_on.png -Test depth_off.png
pwsh tools/compare_dump.ps1 -Reference shadow_on.png -Test shadow_off.png
```

Each file holds raw 32-bit values, one per channel, so the comparison is exact and a reported
delta is a real distance. The two runs must render the *same* scene, which is what
`VKENGINE_FIXED_TIMESTEP` is for: the stress scene's motion otherwise follows the wall clock,
and two runs whose frame rates differ (which is exactly what culling changes) drift apart in
scene phase. Measured this way at 50000 objects with the camera orbiting, the culling changes
**0 of 921600** depth texels and **0 of 12582912** shadow texels, and two runs of the same
configuration are byte-identical as well.

The script refuses a dump that is missing or empty rather than reporting a comparison of
nothing. It used to fall through to its summary line in that case and print `differing=0`,
which is indistinguishable from a perfect match: a run whose dump directory had been deleted
wrote nothing, exited on the failed write, and every comparison against the file it never
wrote came back clean.

`--dump-hiz` (the camera's pyramid, levels stacked) and `--dump-velocity` (the motion vectors,
two 16-bit halves per texel) use the same encoding, and `--dump-velocity` is what makes the
motion-vector path checkable rather than arguable:

```bash
VKENGINE_FIXED_TIMESTEP=0.0166667 VKENGINE_FREEZE_MOTION=1 VKENGINE_NO_JITTER=1 \
    vkengine --smoke-test --frames 20 --stress 50000 --dump-velocity velocity.png
```

In a frozen scene every texel of that dump must be zero except the sky, whose reprojection is
recomputed rather than cancelled and lands at 4.4e-06 in UV units; before the seeding fix in
`docs/scene_architecture.md` stage 8, one frame slot of three reported up to **1.30** there --
a full screen width of motion in a scene where nothing moves. `motion_vectors` is that
comparison, as a test.

`--dump-color` writes the finished frame -- tone-mapped, before the debug overlay -- which is
the ground truth for anything that changes the *draw list*: skipping an instance that was fully
hidden changes no depth value, so only the colour can say it was right. It is compared with
`compare_dump.ps1 -Bytes`; the script's default mode decodes the four bytes as one 32-bit value,
which is right for the depth, shadow and pyramid dumps and wrong here (a colour texel whose bytes
happen to form a NaN decodes unequal to itself). Two things about this dump are worth knowing
before it is used to prove anything:

- **Run-to-run it is not byte-reproducible, and that part is now explained and fixable.**
  `VKENGINE_DETERMINISTIC_ORDER` makes two runs of one configuration identical in **0** of 921600
  texels; without it they differ in 96-132. The cause is the obvious one once measured: the cull
  pass hands out draw slots with an atomic counter, so the draw order varies between runs, and
  where two instances sit at *exactly* the same depth the winner -- and therefore the colour -- is
  decided by that order. The depth buffer cannot record it, because both surfaces are at the same
  depth. The flag fixes it by giving every instance its own slot (rejected ones write an empty
  command) at a cost of 1.07 ms of a 13.7 ms frame at 50000 objects.
- **Systematically, the occlusion culling moves ~0.1% of the texels a few LSB, and the reason is
  coincident depths.** With the order fixed, one frozen 50000-object frame culled and the same
  frame unculled still differ in 954 texels (up to 39 LSB in a channel) while the depth and shadow
  buffers are byte-identical. Exactly one mechanism can do that: the pixel is decided between two
  surfaces at *the same depth*, so removing one of them from the draw list changes the colour and
  leaves the depth value untouched. Whether two of the scene's spheres ever land on the same depth
  is a property of the viewpoint -- and that is what the measurements show, with the rejection
  count standing still at about 30000 in every row:

  | viewpoint (yaw / pitch) | differing texels |
  |---|---|
  | 0.16 / 0.16 (the default) | 690 |
  | 0.0 / 0.16 | 29 |
  | 0.35 / 0.16 | 382 |
  | 0.7 / 0.16 | 251 |
  | 1.2 / 0.16 | **7** |
  | 1.5708 / 0.16 | 299 |
  | 1.2 / 0.0 | 870 |
  | 1.2 / 0.5 | 384 |
  | 0.0 / 0.0 | 364 |

  Same scene, same culling, two orders of magnitude apart, purely from where the camera stands.
  That also accounts for everything else that was measured on the way there: the **cascade**
  decisions change **0** texels (a shadow map cannot show a tie), the temporal and screen filters
  *mask* it rather than cause it (bypassing TAA raises the count to 2012, disabling SSAO to 1674),
  MSAA and the depth resolve are irrelevant (948 at `--samples 1`, 1056 with the farthest sample
  resolved), and the occlusion-bias sweep only looked like a fix at 50000 objects (0 at a bias of
  0.15) because a stricter proof happens to stop culling the tied pairs there -- at 5000 objects
  the count does not move at all (57 at both 0.01 and 0.15). The practical reading: a colour
  comparison between two culling configurations is exact from a viewpoint that avoids ties (7
  texels at yaw 1.2) and needs a tolerance from one that does not (690 at the default), which is
  what `VKENGINE_CAMERA_YAW` and `VKENGINE_CAMERA_PITCH` are for. The depth and shadow dumps are
  unaffected by any of it, which is why they have stayed exact throughout.

## Installing and packaging

```bash
cmake --preset windows-clang-cl
cmake --build --preset windows-clang-cl-release
cmake --install build/windows-clang-cl-multi --config Release --prefix dist/vkengine
cpack --config build/windows-clang-cl-multi/CPackConfig.cmake -C Release
```

On Linux, use the `linux-clang-release` build preset and the
`build/linux-clang-multi` directory. Each platform uses one multi-config build
tree; build and test presets select Debug or Release. Products are placed in the
workspace layout, `binaries/<platform>/<configure>/`, regardless of where the
build tree itself lives, and the executable finds its resources from there -- see the
resource root notes below.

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

- The bindless texture array holds **16** entries (`kBindlessTextureCount`, in
  `core/shader_config.hpp` where the shader's array bound comes from too); the
  scene's 7 procedural textures plus the model's textures must fit that budget. A
  scene that does not fit is refused at startup with the count it needed, because
  the descriptor write has no bound of its own.
- GLSL is validated at build time by the `shaders_check` target (part of `ALL`),
  and compiled at runtime by shaderc with the resulting SPIR-V cached on disk under
  the cache root.
- The pipeline cache (`pipelines.cache`) is written there too, on clean shutdown.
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
STAT_CULL_CASCADE view=1..3 slots=... frustum_passed=... emitted=... hiz_rejected=... decided=... withheld_moved=...                       (VKENGINE_CULL_STATS)
STAT_HIZ_DECIDE decided=... withheld_moved=...                                                                                             (VKENGINE_CULL_STATS)
```

Instance data is partitioned static-first, so only the dynamic tail is rewritten each frame -- at
50000 objects that is 9.92 MB/frame before the split and 2.38 MB after, with 40001 of the 50001
instances static. `STAT_CHUNKS` reports the spatial grid the coarse culling level uses, including the instances excluded
from it for being too large to belong to a cell (a ground plane spans the whole scene, so indexing it
would make every cell's bounds the scene's bounds).

With `VKENGINE_CULL_STATS`, a run also reports where culling actually stands (camera view, 50000
objects): the coarse level rejects 0.1%, the per-object frustum test 5.9%, and `hiz_rejected` is how
many of the survivors an occlusion decision removed. `decided` is what the decision pass at the end
of the frame concluded (the next frame applies it) and `withheld_moved` is how many of those
decisions could not be applied because the instance had moved since. `occluded` is the older, weaker
measurement (one sample at the bounding-sphere centre, an upper bound, rejects nothing) and stays
because comparing it with `hiz_rejected` is what shows how much of the prize the conservative test
actually collects:

| Scene | `frustum_passed` | `occluded` | `hiz_rejected` | drawn (Hi-Z off -> on) | scene pass |
|---|---|---|---|---|---|
| curated demo | 45 | 7 (15.9%) | 0 | 45 -> 45 | 0.146 -> 0.147 ms |
| `--stress 5000` | 3913 | 3510 (89.7%) | 2510 (64.2%) | 3913 -> 1403 | 1.434 -> 0.859 ms |
| `--stress 20000` | 15751 | 14939 (94.8%) | 11539 (73.3%) | 15751 -> 4212 | 3.923 -> 1.940 ms |
| `--stress 50000` | 39513 | 37973 (96.1%) | 30184 (76.4%) | 39513 -> 9329 | 9.124 -> 3.923 ms |

The stress scene's numbers are its own composition, not a property of the renderer: 5% of its instances
are radius-3-to-5 opaque spheres ringing the scene centre at distance 6, and they hide most of what is
inside. That is why 1000 instances score as high as 50000. The curated demo scene is the control: a
hand-placed scene has nothing completely hidden, and the occlusion test correctly rejects nothing
there, so its picture is unchanged by construction.

The counts above come from `VKENGINE_FREEZE_MOTION=1` runs, which reproduce exactly; the times are
medians of three ordinary runs with the culling off and on. An instance that has left the sphere its
decision was certified about is drawn, and `withheld_moved` reports how many decisions that was. At
the default margin that number is 0 in every configuration measured -- the 2x headroom always covers
the one frame between deciding and applying -- so the branch that withholds was verified by making it
reachable instead: `VKENGINE_HIZ_MOTION_MARGIN=0` certifies the instance's current sphere only, 7907
of the camera view's decisions are then withheld at 50000 objects, and the depth and shadow dumps stay
at 0 differing texels against the culling-off reference. Withholding means drawing, so the picture
cannot change; the dump comparison is what says it did not.

> **The late-decision design's three-frame swing was a seeding bug, and it is fixed.** The decisions
> used to swing with a period of three frames -- one slot deciding 2964 instances where the other two
> decided 11540, in the frozen 20000-object scene -- and the frame was slower than the design this
> replaced: 24.2 ms against 14.9 ms at 50000 objects with a moving scene. The cause was not the decision
> timing. `Renderer::fill_objects` seeds its table of previous transforms with the instance's own
> transform when the table's size changes; it used to seed the identity matrix, which says the instance
> stood at the world origin last frame. A frame slot uploads its object buffer's static prefix exactly
> once, so the slot filled on the very first frame kept those identity matrices for the whole run --
> 40001 of 50000 instances -- while the two slots filled a frame later carried real ones. `prev_model`
> has two readers and both then saw a teleport: the occlusion certificate's motion margin, which
> inflated that slot's spheres by the distance to the origin until they proved only 2964 rejections
> instead of 11540 (so a third of the frames were nearly unculled), and the motion vectors. Seeding with
> the instance's own transform makes the three slots agree -- 11540 / 11540 / 11540 in the frozen scene,
> 29871-30030 in the moving 50000 one -- and takes the same measurement from 24.21 ms to **14.93 ms**,
> which is the temporal design's 14.91 ms while still paying for the decide pass and the guard. The
> picture is unchanged: 0 depth and 0 shadow texels before the fix and 0 after it, and the render graph
> is byte-identical. `docs/scene_architecture.md` stage 8 has the A/B, the per-slot counters and the one
> claim this round could *not* measure (that slot's velocity buffer, which the depth and shadow dumps
> cannot see). The earlier recommendation to put the decision back at the start of the frame is
> withdrawn.

The **transparent list** is culled by the same decisions, one pass later in the frame. That list is
built on the CPU -- every instance with `color.a < 1`, sorted back to front, because for a blended
list the order *is* the result -- so it cannot be compacted the way the opaque list is (the cull pass
allocates the opaque slots with atomics, which is exactly the order a blended list must not have).
`transparentCull` walks the list in place instead and sets `instanceCount` to zero for the entries a
decision proved hidden: an indirect command with no instances draws nothing, the survivors keep their
positions, and the CPU's order is untouched. The decision pass now decides transparent instances too,
for the camera view only, since that is the only view the list is drawn in.

| `--stress 50000`, frozen | transparent entries | scene pass | whole frame |
|---|---|---|---|
| decisions applied | 7543 -> **2829 drawn** (4714 emptied) | 2.846 ms | — |
| decisions not applied | 7543 drawn | 4.361 ms | — |
| nothing drawn at all (`VKENGINE_NO_TRANSPARENT`) | 0 | 2.05 ms | — |

Medians of five interleaved pairs after a warm-up pair, 120 frames each, frozen scene: **1.52 ms off
the scene pass (35% of it)**, against a ceiling of 2.70 ms for drawing no transparent geometry at all.
The pass itself costs 0.002 ms.

What the change may *not* do is break the picture, and that is where the check is weaker than the
opaque path's: transparent instances write no depth and cast no shadows, so the depth and shadow dumps
are the easy half -- they are byte-identical, 0 of 921600 and 0 of 12582912, exactly as they should be.
The colour is the real check, and it is not texel-exact: the culling moves 666 texels of 921600
(0.072%) by a few LSB, against a 96-texel noise floor for two runs of the *same* setting. For scale,
the pre-existing **opaque** culling moves 1058 texels (0.115%) in the same scene -- so the transparent
piece is no worse than behaviour that has passed every depth and shadow comparison since stage 5. What
that difference is remains open: it is not the depth resolve (building the pyramid from the farthest
of the four MSAA samples instead of sample zero changes it from 1058 to 1056 texels, i.e. not at all),
and the depth buffer is byte-identical either way, so the culled instances really are behind everything
at every resolved texel. `cull_ground_truth` asserts what the numbers support: both switches do what
they say, depth and shadow are untouched, and the colour stays orders of magnitude below what dropping
a visible instance would cost.

The three shadow cascades make their own decisions against a pyramid built from their own shadow map
layer:

| Scene | cascade 1 / 2 / 3 (`frustum_passed` -> drawn) | shadow pass (off -> on) | GPU frame (off -> on) |
|---|---|---|---|
| curated demo | 45 -> 45, 45 -> 45, 45 -> 45 (0%) | 0.023 -> 0.022 ms | — (too small to read) |
| `--stress 5000` | 4255 -> 3136 / 3169 / 3135 (26 / 26 / 26%) | 2.70 -> 1.35 ms | 4.48 -> 2.62 ms |
| `--stress 20000` | 17005 -> 11733 / 11856 / 11577 (31 / 30 / 32%) | 6.71 -> 5.68 ms | 12.03 -> 8.80 ms |
| `--stress 50000` | 42505 -> 25117 / 24976 / 24802 (41 / 41 / 42%) | 18.01 -> 11.47 ms | 27.96 -> 17.93 ms |

A boundary seen on the ground plane, and what it is not. `sampleCascade` returns "fully lit" for a
sample outside the cascade's light-space box, and that box is fitted to a slice of the *camera's*
frustum -- so a shadow reaching its edge used to stop along a hard, frustum-shaped line across a
floor far larger than any cascade. The lookup now fades out over the outermost 32 texels of the box,
which turns the line into a gradient; the A/B shows the shadow map and the depth buffer unchanged and
the frame moving only along the box edges. The broad light and dark bands on the floor are *not*
that, and the suspects that could be tested are cleared: SSAO's contribution is uniform across the
floor (-32 to -45, no step), a 5x larger slope bias leaves the floor's mean luminance identical
(48.0 / 61.3 / 43.0 at three rows, before and after), the shadow map's resolution changes it by
0.12/255, the transparent list accounts for 1.01% of texels and they sit around the objects, and the
occlusion culling for 0.25%. Finishing it needs the camera the observation came from:
`VKENGINE_CAMERA_YAW` / `VKENGINE_CAMERA_PITCH` reproduce a viewpoint, and `--dump-color` plus the
switch matrix bisects what is left from there.

The rendered result is checked directly rather than through the picture: `--dump-depth`,
`--dump-shadow-map`, `--dump-hiz` and `--dump-velocity` write the depth buffer, the shadow map, the
camera's pyramid and the motion vectors out, and `tools/compare_dump.ps1` compares two runs texel by
texel. With the camera orbiting at 0.02 rad/frame at 50000 objects, with moving instances and with
them frozen, the run with the decisions and the run without them are byte-identical -- **0 of 921600
depth texels and 0 of 12582912 shadow texels** -- and two runs of the same configuration are
byte-identical too, so the comparison is not measuring noise. `VKENGINE_FIXED_TIMESTEP` is what makes
the two runs render the same scene at all. See `docs/scene_architecture.md` stages 7 and 8 for the
decision pass, the certified-sphere guard, and the seeding defect that made one frame slot out of
three decide differently from the other two -- a defect no image comparison can see, because it made
a third of the frames cull less rather than draw differently, and that the motion-vector dump shows
as a screen width of movement in a scene where nothing moves.

Two conclusions worth keeping: CPU work stays under a quarter of the GPU cost even
at 50000 objects, so CPU-side work (parallel command recording) is not the
constraint; and the shadow pass dominates (63% of the GPU frame at 50000 objects)
while raising the light count from 21 to 256 leaves it unchanged and only moves
`cluster` (0.008 → 0.041 ms). The cost is geometry in the cascades, not shading -- which is
why culling casters is what moved the number.

## Environment variables

Diagnostics and tuning. They exist to isolate a rendering artifact or judge a tradeoff
without rebuilding, and they are read where they are used -- for several of them that is
once per frame, and a few are cached in a function-local static. Reading one is a lookup
rather than a syscall, which is why they are not all hoisted.

The accessors are in `src/core/env.hpp`. Two rules apply to every variable below: a switch
is on when the variable is *set*, whatever its value (`VKENGINE_NO_SSAO=0` turns SSAO off,
it does not turn it on), and a numeric one that does not parse keeps its default instead of
becoming 0 (`VKENGINE_LOD_THRESHOLD=of` is ignored rather than disabling the LOD).

| Variable | Effect |
|----------|--------|
| `VKENGINE_LOG` | Log level: `trace`/`debug`/`info`/`warn`/`error`/`off`. Release defaults to `info`, Debug to `debug`. |
| `VKENGINE_DIAG_ORBIT` | Orbits the camera by this many radians per frame. The renderer otherwise has no autonomous camera motion, so this is how artifacts that only appear while the view moves are reproduced (and screenshotted). |
| `VKENGINE_CAMERA_YAW`, `VKENGINE_CAMERA_PITCH` | The camera's fixed angles (radians), defaulting to the pose every measurement in these docs was taken at. They are how the same measurement is repeated from a second viewpoint without a mouse, and the viewpoint is not cosmetic: it decides which of the scene's symmetric surfaces ever land on the same depth, and a comparison of two runs is exact from some viewpoints and a few hundred texels short of exact from others. |
| `VKENGINE_TAA_FEEDBACK` | Overrides the static-pixel temporal feedback. `0` bypasses history entirely, which separates "the current frame is wrong" from "history accumulation is wrong". |
| `VKENGINE_NO_SSAO` | Set to anything to make the SSAO pass emit an unoccluded buffer, isolating it from the rest of the chain. |
| `VKENGINE_LOD_THRESHOLD` | Overrides the angular radius at which the reduced mesh is used. `99` forces the LOD everywhere; `0` disables it. |
| `VKENGINE_SHARPEN_MOTION` | Constant in the motion attenuation of the unsharp mask (`1.0` default, `0` disables the attenuation). |
| `VKENGINE_CULL_STATS` | Prints `STAT_CULL`, `STAT_CULL_CASCADE` and `STAT_HIZ_DECIDE`: the reject reasons, the occlusion decisions this frame made (per view) and how many of them the cull pass applied. The counter blocks are per view, so the camera's funnel and each cascade's are separate numbers. Waiting for the GPU before the readback is part of this: the counters live in host-visible memory, so reading them while frames are still in flight reports whichever frame happened to have finished. |
| `VKENGINE_OCCLUSION_BIAS` | The relative depth slack the occlusion test uses, as a fraction of the instance's centre distance (default `0.01`). |
| `VKENGINE_NO_HIZ` | Turns the occlusion decisions off for every view. The pyramids and the decisions are still computed, so a run with and without it differs in exactly one thing: whether the decisions are applied. This is how "the draw list shrank" and "what was drawn did not change" are measured separately. |
| `VKENGINE_NO_HIZ_CASCADE` | Turns the decisions off for the shadow cascades only, leaving the camera's exactly as it was. This is how a change in the shadow pass is attributed to the cascade decisions rather than to the camera's. |
| `VKENGINE_NO_HIZ_TRANSPARENT` | Turns the decisions off for the transparent draw list only, leaving the camera's opaque ones and the cascades' exactly as they were. This is how a change in the transparent pass is attributed to the transparent decisions rather than to the camera's. |
| `VKENGINE_DETERMINISTIC_ORDER` | Writes every instance's draw command at its own slot and lets the draw count say how many slots to read, instead of handing slots out with an atomic counter. The frame becomes reproducible -- two runs of the same configuration differ in **0** of 921600 texels, against 96-132 without it -- because the visible-surface decision between two instances at *exactly* the same depth is made by draw order, and an order that comes from a race makes the colour follow the race. It costs the draw issuing one command per instance instead of one per visible instance: +0.60 ms on the scene pass and +0.44 ms on the shadow pass at 50000 objects (+1.07 ms, 7.8% of the frame). A diagnostic for now; the reason to make it the default would be a colour comparison that is exact rather than bounded. |
| `VKENGINE_HIZ_COUNT_ONLY` | Counts the decisions without applying them, for every view. Every instance is then drawn, which separates "is the decision right" from "what do the rejections do to the depth they were decided from". |
| `VKENGINE_HIZ_IGNORE_MOTION` | Applies a decision even to instances that have left the sphere it was certified about -- the thing the containment check exists to prevent. It is how that check's cost is measured (`docs/scene_architecture.md` stage 8). |
| `VKENGINE_HIZ_MOTION_MARGIN` | Multiple of an instance's observed per-frame displacement that the occlusion decision adds to its radius, i.e. how much room the certified region is given to grow before the cull pass applies the decision. `2` by default, which at the scene's motion rates always covers the one frame in between: with it, `withheld_moved` is 0 and the "left the region" branch never runs. `0` certifies the instance's current sphere only, so any instance that moves is withheld instead of dropped (measured: 7907 of the camera view's decisions at 50000 objects, 4017/3761/4168 in the three cascades) -- which is how that branch is exercised and its conservatism verified rather than assumed. |
| `VKENGINE_FIXED_TIMESTEP` | Drives the scene's motion from the frame counter (`time = frame * value`) instead of the wall clock. Without it two runs of the same command render different scenes whenever their frame rates differ -- which is exactly what a performance change causes -- so it is what makes the dump comparisons above, and any cross-build comparison of the rejection counts, meaningful. |
| `VKENGINE_FREEZE_MOTION` | Skips the scene's motion drivers, so consecutive frames render identical geometry. Together with `VKENGINE_NO_JITTER` this is the fully still configuration the decisions are exact in. |
| `VKENGINE_NO_JITTER` | Pins the TAA jitter to zero, making frames' depth buffers identical. It makes TAA alias (that is what the jitter is for), so it is a diagnostic for the occlusion passes rather than a setting. |
| `VKENGINE_NO_CHUNK_CULL` | Runs the per-object test only. Comparing the emitted count against a two-level run is how the coarse level is checked for rejecting something it should not; the two agree exactly. |
| `VKENGINE_NO_TRANSPARENT` | Empties the transparent draw list, so the transparent pass draws nothing. The image is deliberately wrong; the timing is the measurement, and it is the ceiling on what culling that list could ever buy: the pass costs **2.70 ms** of a 21.4 ms frame at 50000 objects and **2.22 ms** of 10.5 ms at 20000, and the list is built and sorted on the CPU either way. |
| `VKENGINE_NO_STREAM` | Skips the asynchronous mesh stream. It is a determinism switch: the decode finishes on a worker thread, so *when* the streamed instances join the scene depends on scheduling -- two runs of the same command differ by a few thousand pixels because one of them had them a frame earlier. Any comparison of two runs' images needs it set first. |
| `VKENGINE_TILE_OVERFLOW` | Marks every tile as having overflowed its light list, so the shading loop takes the path it takes when a tile really holds more lights than `kMaxLightsPerTile`. That path is otherwise unreachable on demand, and this is what makes "the truncated list does not change the image" a comparison instead of a claim: with `VKENGINE_NO_STREAM` and `VKENGINE_TAA_FEEDBACK=0`, the two runs are identical in **0** of 921600 pixels. |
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
src/passes/   the passes (cull/cluster/shadow; sky, gbuffer, forwardDepth, forwardColor,
              deferredLighting, transparent -- the scene, split by render path; depthCopy,
              hizBuild/hizDecide, ssao, taa, bloom, post, ui)
shaders/      GLSL sources (hot-reloadable)
assets/       model files and other runtime content
scenes/       editable scene descriptions
third_party/  the dependency set: vcpkg.json and overlay ports, no sources
binaries/     build products -- binaries/<platform>/<configure>/ for the engine, and
              binaries/third_party/<platform>/<configure>/<package>/ for the
              dependencies it links (generated)
cache/        compiled SPIR-V and the Vulkan pipeline cache (generated)
```

> ### Resource root
>
> `shaders/` and `assets/` are resolved through **one** root rather than one path per
> kind. Resolving them separately gave each its own candidate list, and the product
> of those lists includes states nobody wants -- a fresh asset tree beside the
> executable with the shaders still coming from the source tree renders something
> that is neither the installed nor the development configuration, without saying
> so. A single decision cannot produce that state.
>
> `--root DIR` (or the `VKENGINE_ROOT` environment variable; the flag wins) names it
> explicitly, and a root that does not hold both directories is an error rather than
> a hint -- falling back to the search would make a typo render from a different
> tree. Without it the root is the first of these that holds both: beside the
> executable, `<exe>/../../..` (the workspace layout above, which is what a build in
> this repository produces), `<exe>/../share/vkengine` (the installed layout), then
> the source tree.
>
> A model named in a scene file is resolved relative to `assets/`, so
> `"model": "models/teapot.glb"` reads `assets/models/teapot.glb`.
>
> Writable state is deliberately **not** part of that root. A checkout and an
> unpacked distribution want the cache inside it -- one directory holds all the
> state, and deleting it resets everything -- but an installed root lives under
> `share/` or `Program Files`, which is read-only by design and shared between users,
> so a cache written there would be wrong even where it is permitted. The runtime
> therefore probes `<root>/cache` and uses it when it can actually be written to,
> falling back to the platform's per-user cache (`%LOCALAPPDATA%`,
> `$XDG_CACHE_HOME` or `~/.cache`, `~/Library/Caches`). When neither is writable the
> caches are disabled and shaders are recompiled on each launch, which is slower but
> still correct.
>
> Content lives under `assets/` rather than inside `third_party/`, which is where
> FetchContent puts the dependencies: a model the project ships is not a third-party
> dependency.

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
