# vkengine architecture

## Filesystem layout

Four directories, one rule each: read-only content is found through a single resource
root, writable state through a cache root, and build products are placed where the
executable can find the resource root without being told.

```
<root>/
  shaders/                                       read-only, hot-reloadable GLSL
  assets/                                        read-only runtime content (models, textures)
  scenes/                                        editable scene descriptions
  third_party/                                   vcpkg.json and overlay ports; no sources
  cache/                                         generated: SPIR-V and pipelines.cache
  binaries/<platform>/<configure>/               generated: vkengine and the test binaries
  binaries/third_party/<platform>/<configure>/<package>/
                                                 generated: the dependencies, one directory each
```

The resource root is resolved once, at startup, in `core/paths.cpp`. It is the first
candidate that holds **both** `shaders/` and `assets/`: beside the executable,
`<exe>/../../..` (the workspace layout above, which is what a build in this repository
produces), `<exe>/../share/vkengine` (the installed layout), then the source tree.
`--root DIR` or `VKENGINE_ROOT` replaces the search, and a named root that does not hold
both is a startup error rather than a hint -- falling through would make a typo render
from a different tree, which is the state a single root exists to prevent.

One root rather than one path per resource kind, because separate lists multiply into
combinations nobody wants. A fresh asset tree beside the executable with the shaders
still coming from the source tree is one of them, and it renders something that is
neither the installed nor the development configuration without saying so.

Writable state is deliberately not part of that root. A checkout and an unpacked
distribution want the cache inside it -- one directory holds all the state and deleting
it resets everything -- but an installed root lives under `share/` or `Program Files`,
which is read-only by design and shared between users, so a cache written there would be
wrong even where it is permitted. The runtime probes `<root>/cache` for writability, by
writing a file rather than by asking `create_directories` (which reports success for a
directory that already exists on a read-only mount), and otherwise uses the platform's
per-user cache location. With neither writable, caching is disabled instead of the
launch failing: shaders still compile, they are just compiled again on every run.

Nothing here depends on the working directory -- the cache path comes from the root, the
root from the executable's location -- so a run started from anywhere behaves the same.

The engine acquires nothing. `cmake/deps.cmake` reads
`binaries/third_party/<platform>/<configure>/<package>/` and declares one target per package;
`setup.bat` / `./setup.sh` -- both thin wrappers around `third_party/build.py` -- are the
only things that write that tree, and the only things in
the project that runs vcpkg. Keeping the two apart means a configure never pays for a
dependency solve, the compiler used for third-party code is not a property of the engine's own
configuration, and a build has no network step -- a missing package fails the configure with
its name and the command that produces it, instead of quietly being fetched.

The configuration is a sibling of the package rather than a subdirectory inside it, which is
what lets a single configure of a multi-config generator reach both trees: every path in
`deps.cmake` selects its file with `$<CONFIG>` at generate time. Package-to-package
dependencies (spdlog on fmt, shaderc on glslang and SPIRV-Tools) are declared by hand there,
because the CMake config files that record them belong to a package manager this build does
not consult.

## Frame flow

`Renderer::draw_frame` waits only for the current frame-parity fence, retires
completed staging uploads, updates host-visible scene data, builds the frame's
Render Graph, records it, and submits once to the graphics/present queue.

Because three frames are genuinely in flight (the fence waited on is the current
slot's, and a submission waits for nothing but the swapchain image, the upload
timeline and the frame timeline below), **every resource that outlives one frame
exists once per frame slot** -- the depth copy, the Hi-Z pyramids and their cascades,
the occlusion decisions, the cascade shadow map, the point lights and the tile
list/grid. That is the whole of the cross-frame synchronization story for them: a
slot's resources are only ever touched by frames sharing that slot, and those are
serialized by the slot's fence, so no cross-frame barrier or semaphore is needed. The
render graph cannot express a cross-frame dependency at all -- `clear()` resets every
resource's tracked state each frame -- so a new resource that outlives a frame has to
be replicated per slot, not shared. Resources that are shared across frames instead
(the scene descriptors' bindless textures, the IBL views) are immutable after init,
which is what makes sharing them safe.

**The TAA history is the one exception, and the reason is temporal.** It stays a single
ping-pong pair shared by every frame in flight, because TAA reprojects its *immediate
predecessor's* output: the motion vectors it reprojects by describe one frame of camera
motion, so feeding it an image three slots old would move that image to the wrong place
-- a visible flicker, not a subtle error. Replicating the pair per slot would also make
each slot an independent accumulation chain, so consecutive frames would present
different phases of the same effect. What orders the shared pair -- and the other
cross-frame hand-offs that are not replicated per slot -- is a **frame timeline semaphore**:
each submission signals the next value and waits for the previous one at `ALL_COMMANDS`.

The wait sits at `ALL_COMMANDS` rather than at one stage, and that is deliberate. The history
is read by a *fragment* shader, but two of the other shared hand-offs are read by compute: the
occlusion decisions the cull pass applies, and the depth copy it reads. A wait that named only
`COLOR_ATTACHMENT_OUTPUT` would order the history read and leave those unordered, which is the
kind of gap that stays invisible until the frame timing changes. The cost is that a frame's
compute no longer overlaps its predecessor's; that is the conservative choice until each
hand-off can name its own first consumer stage and be shown to remain ordered.

CPU-decoded geometry is copied by a transfer queue. Each upload signals a
monotonic timeline semaphore value; the graphics submission waits on the latest
value, so startup and streamed uploads do not require a CPU fence wait. Buffers
used by both queue families use concurrent sharing when a dedicated transfer
family is available.

## Render paths

Two complete paths share everything except where a surface is shaded, and the configuration
picks between them (`RenderPath`, resolved by `choose_render_path` against the device's sample
counts). The passes below are all registered with the graph on every run -- so `PassId` names the
same timestamp slot either way -- and the ones belonging to the other path declare nothing.

```
both:        cull -> transparentCull -> cluster -> shadow -> sky
deferred:    gbuffer -> ssao -> deferredLighting -> transparent
forward:     forwardDepth -> ssao -> forwardColor -> transparent
both:        depthCopy -> hizBuild -> hizDecide -> taa -> bloom -> post -> ui
```

A G-Buffer is recorded at **one sample per pixel** by construction: the whole point is a
per-pixel material resolve, and multisampling it would either shade every sample (which is what
the forward path already does, with none of the deferred path's benefits) or need a per-sample
resolve of four targets. Edges are the temporal pass's job there, which is why `Auto` reads the
sample count as the decision: no MSAA means deferred, an explicit multisample request means
forward.

The four targets are base colour (sRGB, so the hardware's encode on write is the decode the
lighting pass gets on read), the normal in octahedral form alongside roughness and metallic, the
emitter, and the motion vectors. **The world position is deliberately absent**: it is recoverable
exactly from the depth and the pixel's own coordinate, using the inverse of the jittered
view-projection the frame was rendered with.

The sky is drawn **first**, into the HDR target and the motion vectors, so the geometry passes
load both rather than having to test depth to avoid destroying them. The deferred resolve then
writes only the pixels the G-Buffer recorded -- a pixel with no surface keeps the sky -- and the
transparent pass composites against the opaque depth without writing it. The HDR target's alpha
accumulates how much of each pixel came from blended geometry; the temporal pass reads it as a
weight on the history, never as a substitute for a motion vector.

Both paths run the *same* lighting code. `lighting.glsl` holds the BRDF, the cascade lookup, the
tiled point-light walk and the IBL, and takes a `Surface` struct that the forward path fills from
interpolated varyings and the deferred path from the G-Buffer. The ambient occlusion scales the
indirect term inside that function, where the term it is meant to scale is still separable.

## Render Graph

Pass declarations are compiled by the backend-independent graph compiler. It
adds RAW, WAR and WAW dependencies, leaves read/read uses independent, folds
duplicate uses and produces a stable topological order. Alias-memory handoffs
are explicit extra edges. Image state is tracked per mip and array layer, and the
per-use barrier decision lives in `graph/barrier_rules.hpp` so it can be unit
tested without a device (`tests/test_barrier_rules.cpp`).

Passes hand resources to each other through `RenderState::outputs`, indexed by
`OutputSlot` and reached via `pass_output()`. Slots are named per resource rather
than per pass: the scene publishes several (colour, velocity, depth, the G-Buffer) from
different passes, and a per-pass index would alias them together.

Every slot is reset to `kInvalidHandle` at the top of each frame's `build_graph()`,
before any pass declares. A pass that does not publish on the active path never writes
its slot, and without the reset a reader would see the *previous* frame's handle -- which
the transient pool may since have aliased onto a different image, so the frame renders
into the wrong attachment. That failure surfaces as a format mismatch in a later pass,
which is where it was found.

**Declaration order is program order.** `compile_graph()` derives only forward
edges: `last_writer < pass` and `reader < pass` come from a single scan in declaration
order, and an alias edge carries `lastA < firstB` by construction. A graph whose edges
all point forward can only topologically sort to the identity permutation, and cannot
contain a cycle -- so the dependency pass inserts barriers, and never reorders passes.
A pass that reads a resource a *later* declared pass writes is not moved ahead of it:
it runs first and reads undefined contents, because the graph's first touch of a
transient is an `UNDEFINED`-layout transition, which discards rather than preserves.
Declare producers before consumers. (The reordering and cycle-detection paths in
`graph_compiler.hpp` are exercised by `tests/test_graph_compiler.cpp` with explicit
extra edges; no input the render graph itself produces reaches them.)

That property is also what keeps the lifetime coordinates honest: per-resource
lifetimes, which feed the alias packing, are measured in the declaration indices
recorded during `declare()`, and `compile_dependencies()` runs inside `execute()`.
The two coordinate systems agree because the execution order *is* the declaration
order. Should the compiler ever genuinely reorder -- pass culling or parallel
recording would need it to -- the lifetime inputs must switch to execution-order
coordinates first, and until then `order_` should be asserted to be the identity.

Transient images are greedily packed by lifetime into one alias heap per frame
parity. Images that require dedicated Vulkan allocations bypass the heap, as do
images that cannot legally share a `bufferImageGranularity` page with their
neighbours. A changed schedule rebuilds only the retired parity after its fence has
completed.

The ImGui panel shows execution order and can export `render_graph.dot`. The same
export is available non-interactively:

```bash
vkengine --smoke-test --frames 3 --dump-render-graph render_graph.dot
```

## Scene representation

`src/scene/` holds an engine-independent description of a scene (`SceneData`:
meshes, materials, instances, lights, motion drivers) and the builders that produce
it. The description carries no storage policy -- no buffer offsets, no chunks, no
acceleration structure -- because those are the manager's decisions; it stores TRS
with a quaternion rather than a matrix, because a matrix in a content format invites
code that decomposes it back; and it holds no camera, environment or quality
settings, because those belong to the renderer and mixing them in makes "load a
different scene" silently reset the image quality.

The description has two producers -- the in-code builders and a JSON scene file
(`scene_file.hpp`) -- and both yield the same `SceneData`, so the renderer cannot
tell them apart. `--dump-scene` exports whatever the run built and `--scene` loads
one back; they are exact inverses, and the test checks that field by field rather
than trusting it. Diagnostics name the offending field as a JSON path
(`instances[3].mesh`), because a semantic error -- an out-of-range reference, an
unknown enum name -- is detected after parsing, where a line number is no longer
available, and the field is what the reader needs anyway.

`SceneManager` is the runtime representation: the same content laid out the way the
renderer consumes it. It preserves instance order exactly (motion vectors and the
transparent sort address instances by index), attaches each instance's material
parameters and resolved texture slot, and owns the motion drivers -- so `is_static`
is derived from the motion list rather than set by hand, and the validator refuses a
scene where the two disagree.

The device-side mapping from a `TextureRef` to a descriptor slot is a lookup the
renderer supplies (`Renderer::resolve_texture_slot`), not something this layer knows:
which slot a texture lands in is binding policy, and the layer stays testable without
a device because of it.

The builders take a `SceneContentInfo` describing what the backend can supply
(procedural texture count, where the loaded model's textures and meshes land)
instead of reaching for the backend, for the same reason.

`tests/test_scene_builder.cpp` compares the ported builders against a transcription
of the handwritten scenes they replaced -- every field of every instance and light,
maximum deviation 0 across 1423 fields for the gallery and 140359 for the stress
scene at 5005 objects. That transcription is what makes "the port changed nothing" a
measurement rather than a claim, and it is kept as the independent reference for the
file round trip as well.

## Renderer data flow

Scene instances live in host-visible per-frame SSBOs, ordered static-first. The
partition is what makes the storage decision pay: the static prefix is written once
per buffer and never again, and each frame rewrites only the dynamic tail (at 50000
objects, 2.38 MB/frame instead of 9.92 MB). A storage slot is therefore no longer an
instance index, so the renderer keeps an instance -> slot table; the cull compute pass
reads it to emit the correct `firstInstance`, because the vertex shader indexes the
same array with `gl_InstanceIndex`. `STAT_UPLOAD` reports the resulting bytes per
frame, which is the measurement this exists for.

The cull compute pass tests
bounding spheres against one frustum per view and emits indexed indirect commands:
the camera view (LOD-selecting, feeding the opaque and transparent draws) plus one
view per shadow cascade, which culls against the light frustum and always uses
full-detail geometry. Tiled light lists are built by compute and consumed by the
scene fragment shader. Two details of how the commands are written matter beyond the
culling itself. The dispatch is rounded up to a whole workgroup, so the shader skips
invocations past the object count -- before that guard existed, those slots held the
zero-initialised capacity slack, which reads as an instance at the origin with
`color.a == 0` and was counted in the funnel's `transparent` bucket (50048 slots and
7543 transparent at 50000 objects, against 50005 and 7500 with the guard). And slots
are handed out with an atomic counter, so the draw order is a function of which
invocation reached the counter first: that is invisible in the depth buffer (two
instances at equal depth write the same value whichever order they come in) but not in
the colour, where it decides which of them wins the pixel. `VKENGINE_DETERMINISTIC_ORDER`
gives every instance its own slot instead, which makes a frame reproducible at the cost
of the draw reading one command per instance (1.07 ms of a 13.7 ms frame at 50000).

The camera view also carries an **occlusion decision**, and it is made at the *end* of the
frame rather than the start. `HiZBuildPass` turns the scene pass's depth into a pyramid of
distances (half resolution at level 0, each texel the farthest of the 2x2 it covers), and
`HiZDecidePass` -- in the same frame, a few passes later -- tests every instance against it:
the instance is marked occluded when every texel of its screen rectangle holds a surface
nearer than its own nearest point. The decisions are written to a per-frame buffer with the
transform they were made about, and the *next* frame's cull pass applies them: it drops the
instances whose bit is set and whose transform is unchanged.

Deciding from the frame's own depth is what makes each rejection a statement about that
frame -- drawing the instance could not have changed a single depth value under its
rectangle -- rather than a prediction about it. It also removes the failure the earlier
design had: an instance that *was* drawn this frame has its own pixels in the pyramid, so it
can never be rejected, and the decision cannot oscillate because a previous rejection
thinned the buffer it is tested against. The cost is timing: the decision is one frame old
when applied, which is why the guard exists (an instance that moved since is drawn), and why
the camera's own motion makes the certificate an approximation bounded by one frame instead
of three.

Each **shadow cascade uses the same test** against a pyramid built from that cascade's own
shadow map layer, with the light's orthographic projection. Two parts of the shared test
have to branch on the projection: the depth-to-distance conversion (perspective divides,
`d = b / (ndc + a)`; orthographic recovers the distance from the NDC depth,
`d = (b - ndc) / a`) and the screen radius of a bounding sphere (perspective divides by
range, orthographic does not). Which one applies comes from `proj[2][3]`, not from a
separate flag that could disagree with the matrix.

The shadow lookup itself now fades out at the edge of the cascade's light-space box. That box is
fitted to a slice of the *camera's* frustum, and outside it there is no depth to compare
against, so `sampleCascade` returns fully lit -- right in value, wrong in shape: the ground
plane is far larger than any cascade, so a shadow that reaches the box edge used to stop along a
hard line that belongs to the frustum rather than to the scene. The lookup mixes toward "lit"
over the outermost 32 texels of the box, which turns that line into a gradient, measured in the
shadow map's own texels so the penumbra does not change with what the cascade covers. A/B with
the fixed timestep the engine's other comparisons use: the shadow map and the depth buffer are
byte-identical (the fade is in the shading, not in the pass), and the frame moves only along the
box edges -- 0 texels at 32, 65 texels by one LSB at an exaggerated 400, because in the views
measured the floor is lit on both sides of those edges. It is a fix for the case where a shadow
does reach the edge, and *not* the explanation of the floor's broad dark bands: those are
independent of the shadow bias (a 5x larger slope factor leaves the floor's mean luminance
identical) and of the shadow map's resolution (0.12/255 between 2048 and 4096).

The **transparent list** is culled by the same decisions, and it needs its own pass because it
is built differently: the CPU writes every instance with `color.a < 1` into an indirect buffer
sorted back to front, since for a blended list the draw order is the result. Compacting that
list the way the opaque one is compacted -- an atomic counter handing out slots -- would
produce an arbitrary order and change the picture, so `transparentCull` walks the list in
place and sets `instanceCount` to zero for the entries a decision proved hidden: an indirect
command with no instances draws nothing, and the survivors keep their positions. It runs
between the cull pass and the scene pass, applies the camera view's decisions only (the
transparent list is drawn by the camera alone), and costs 0.002 ms per frame. Measured on the
frozen 50000-object scene: 4714 of 7543 entries emptied, and the scene pass drops from a
median 4.361 to 2.846 ms -- 1.52 ms, against a 2.70 ms ceiling for drawing no transparent
geometry at all. The depth and shadow buffers are byte-identical, as they must be (those
instances write no depth and cast no shadows); the colour moves 666 of 921600 texels by a few
LSB against a 96-texel noise floor, which is the same order as what the opaque list's culling
has always done (1058 texels) and is not explained by the depth resolve -- see the README,
where the measurement is written down along with what was ruled out.

The verification is a **texel-by-texel comparison of the rendered result**: `--dump-depth`
and `--dump-shadow-map` write the camera's depth and the shadow map out as raw 32-bit
values, and `tools/compare_dump.ps1` compares two runs. Rendering with the decisions and
without them produces byte-identical depth and shadow maps in every configuration measured
(camera still or orbiting at up to 0.02 rad/frame, 20000 and 50000 objects, instances moving
or frozen), and two runs of the same configuration are identical as well, so the comparison
is not measuring noise. `VKENGINE_FIXED_TIMESTEP` makes the stress scene's motion
frame-deterministic, which is what lets two runs be compared at all -- the scene's orbit is
otherwise driven by the wall clock, so runs with different frame rates render different
scenes. This replaced a validation pass that re-ran the same test against the current frame:
it could not fail, and a check that cannot fail is worse than none.

`--dump-velocity` extends the same encoding to the motion vectors (two 16-bit halves per
texel, four bytes, one RGBA pixel), and it exists because the motion vectors are the *other*
reader of the previous transform the occlusion certificate is built from: the depth and shadow
maps were byte-identical across the whole of the stage 8 seeding defect, while a still frame
of the defective build reported motion vectors of 1.30 in UV units -- more than a screen width
-- on one frame slot out of three, against 4.4e-06 (the sky's reprojection noise) on the other
two. Its copy is recorded inside the TAA pass rather than at the end of the frame, because the
velocity target is a graph transient whose last reader is that pass; when the dump is not
requested the copy is not recorded, which is why the flag changes no pass and no edge of the
graph. Every dump switch also now has a run asserted against the validation verdict
(`tests/test_dump_flags.cpp`): `--dump-hiz` had been copying an image created without
`VK_IMAGE_USAGE_TRANSFER_SRC_BIT` since it was added, and nothing was reading those runs'
verdicts.

`VKENGINE_CULL_STATS` reports the funnel per view, the decisions each frame makes and what
the cull pass applied. Measured at 50000 objects: the camera view rejects 76% of the
instances that pass its frustum and the three cascades reject around 41% each, which takes
the scene pass 9.1 -> 5.8 ms and the shadow pass 18.0 -> 11.5 ms. Post-fix medians under a
stricter protocol (40 frames, fixed timestep, 5 runs) give 18.4 -> 11.0 ms for the shadow pass
and 9.8 -> 3.9 ms for the scene pass; the shadow column is comparable across the two protocols
and the scene column is not, because it moves with which scene state the sampled frame lands
on while the instances are orbiting. The rejection counts are the stable part: frozen, the
camera view decides 30184 and the cascades 17388 / 17529 / 17703 on every frame slot.

**The three-frame swing in the decisions was a seeding bug, and it is fixed.** The decisions used to
swing with a period of three frames (one frame slot deciding 2964 instances where the other two decided
11540, in the frozen 20000-object scene), and the frame was slower than the temporal design this
replaced: 24.2 ms against 14.9 ms at 50000 objects with a moving scene. The cause was not the decision
timing. `Renderer::fill_objects` seeds its table of previous transforms with the instance's own
transform when the table's size changes; it used to seed the identity matrix, which says the instance
stood at the world origin last frame. A frame slot uploads its object buffer's static prefix exactly
once, so the slot that filled its buffer on the very first frame kept those identity matrices for the
whole run -- 40001 of 50000 instances -- while the two slots filled a frame later carried real ones.
`prev_model` has two readers, and both of them then saw a teleport: the occlusion certificate's motion
margin, which inflated that slot's sphere by the distance to the origin until it could only prove 2964
rejections instead of 11540 (a third of the frames were nearly unculled, which is what the shadow pass
shows), and the motion vectors. After the fix the three slots decide identically -- 11540 in the frozen
scene, 29871-30030 in the moving 50000 one -- and the same measurement that gave 24.21 ms before the
change gives 14.93 ms after it, which is the temporal design's 14.91 ms while still paying for the extra
decide pass and the guard. The picture is unchanged (0 depth and 0 shadow texels, before and after) and
the render graph is byte-identical: the fix removes work, it does not draw differently. What it also
fixes, without having measured it, is that slot's velocity buffer -- `scene.vert.glsl` reads `prev_model`
for the motion vectors too, and the depth and shadow dumps cannot see that path. The verification tooling
(`--dump-depth`, `--dump-shadow-map`, `--dump-hiz`, `VKENGINE_FIXED_TIMESTEP`, tools/compare_dump.ps1)
was worth keeping either way: it is what makes any of these claims checkable rather than plausible. What
it could *not* see, and what found this bug, is the per-frame counter -- a defect that makes one frame
slot out of three cull less is invisible to an image comparison and shows up only as a timing
difference.

That is why the counter invariants are tests now, not a habit. `cull_slots` runs the engine three
times, ending on three different frame slots, and asserts they decide the same number of instances
and that each applied what it decided; reverting the seeding fix makes it fail (2964 / 11540 / 11540)
while the ground-truth test keeps passing, which is the whole point. `cull_guard` exercises the branch
that withholds a decision when the instance has left the certified region: with the region's margin
forced to 0 that branch runs (7907 decisions withheld of the camera view's ~30200, 4017 / 3761 / 4168
in the cascades) and the dumps stay at 0 differing texels, which is the conservative direction shown
rather than assumed. `cull_ground_truth` fixes the texel comparison itself, including the control that
50000 instances against 1000 must differ. All three are registered under `VKENGINE_ENABLE_GPU_TESTS`
and skip rather than fail where there is no device.

HDR scene color flows through SSAO, TAA, bloom and ACES tonemapping. Exposure,
bloom, AO, contrast, saturation and sharpening are adjustable in the debug UI.
Albedo textures are sampled through sRGB formats (the normal map stays linear), and
exposure is applied exactly once, by the first bloom stage, before the highlight
threshold. Which pattern lands in which bindless slot is written down once, in
`kProceduralTextureSlots`, and both directions of that table are derived from it: the
procedural textures are *generated* from the entry a slot holds, and the fragment
shader is handed the one slot it names (the normal map's) through the scene UBO. Both
halves matter because a slot's format follows its entry too: the normal map lived in
the ground slot for a while, where it was sampled as sRGB color, and a literal index in
the shader followed it there -- a floor whose albedo was a brick bump and whose shading
normal came from a colour texture, which reads as a hard-edged dark wedge on the ground
that moves with the camera.

TAA reprojects the history along the motion vectors, clamps it to the 3x3
neighborhood of the current frame (in RGB; a YCoCg variance clip is not
implemented), and rejects it outright where the reprojected position sits at a
different depth (a disocclusion) or outside the viewport. The motion it reprojects by
is the velocity buffer's value *minus* the projection jitter: the jitter is part of the
matrix the velocity is computed from, so for a static pixel the buffer holds the
jitter's own frame-to-frame shift -- up to 0.95 of a pixel -- and fetching the history
at that offset lands on a different surface wherever the content is thinner than a
pixel. That is what made the accumulator behave as "the current frame mixed with a
nearby sample" rather than an average over jitter phases, and correcting it took the
share of edge pixels changing by more than 8/255 between two frames from 40.1% to
0.9%. Its feedback follows the
per-pixel motion: static pixels keep a high weight, moving ones fall back toward
the current frame. The unsharp mask in the post pass is attenuated by the camera's
angular speed, because it amplifies exactly the frame-to-frame edge difference the
accumulator has not resolved yet.

Image-based lighting builds a full mip chain for the environment cubemap and
prefilters specular with importance sampling at a mip level derived from the GGX
pdf, with a luminance clamp on individual samples and on the result, so the sun
disc cannot land in one prefiltered level as a permanent bright speck.

## Verification

The CPU suite covers math, alias overlap/handoffs, dependency hazards, stable
topological ordering, cycle detection and subresource range validation. The GPU
smoke mode renders a bounded number of hidden frames and fails on Validation
Layer errors.

`--smoke-test` implies `--require-validation`: the run exits non-zero (code 3) if
validation is requested but not actually active, instead of reporting "passed"
while collecting nothing. The startup log always states `Validation active: yes`
or `no`. Windows and Linux builds run in GitHub Actions; GPU smoke remains opt-in
for machines with a representative Vulkan driver, so the validation path is not
exercised by the default CI job.
