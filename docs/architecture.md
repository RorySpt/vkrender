# vkengine architecture

## Frame flow

`Renderer::draw_frame` waits only for the current frame-parity fence, retires
completed staging uploads, updates host-visible scene data, builds the frame's
Render Graph, records it, and submits once to the graphics/present queue.

CPU-decoded geometry is copied by a transfer queue. Each upload signals a
monotonic timeline semaphore value; the graphics submission waits on the latest
value, so startup and streamed uploads do not require a CPU fence wait. Buffers
used by both queue families use concurrent sharing when a dedicated transfer
family is available.

## Render Graph

Pass declarations are compiled by the backend-independent graph compiler. It
adds RAW, WAR and WAW dependencies, leaves read/read uses independent, folds
duplicate uses and produces a stable topological order. Alias-memory handoffs
are explicit extra edges. Image state is tracked per mip and array layer, and the
per-use barrier decision lives in `graph/barrier_rules.hpp` so it can be unit
tested without a device (`tests/test_barrier_rules.cpp`).

Passes hand resources to each other through `RenderState::outputs`, indexed by
`OutputSlot` and reached via `pass_output()`. Slots are named per resource rather
than per pass: the scene pass publishes three (resolved color, velocity, depth) and
a per-pass index would alias them together.

Known limitation: per-resource lifetimes (which feed the alias packing) are
computed from the pass indices recorded during `declare()`, and `compile_dependencies()`
only runs inside `execute()`. The declaration order currently equals the execution
order, so the two coordinate systems agree; if compilation is ever moved ahead of
recording (a prerequisite for pass culling or parallel recording), the lifetime
inputs must be switched to execution-order coordinates first.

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
scene fragment shader.

The camera view also carries an **occlusion estimate and rejection**. `HiZBuildPass`
turns the scene pass's depth into a pyramid of distances (half resolution at level 0, each
texel the farthest of the 2x2 it covers), and the cull pass drops an instance when every
texel of its screen rectangle is nearer than its own nearest point. The rectangle is the
union of the instance's footprint in the current frame and in the previous frame, because
the pyramid is built from the previous frame's depth: an instance that moved, or a camera
that moved, would otherwise be compared against stale pixels. The pyramid is one image per
frame in flight, like the depth copy and for the same reason (the frames that touch one
slot's pyramid are the ones its fence serializes), and it is cleared to a very large
distance at creation so the first frames cannot reject from uninitialized memory.

Each **shadow cascade uses the same test** against a pyramid built from that cascade's own
shadow map layer, with the light's orthographic projection. Two parts of the shared test
have to branch on the projection: the depth-to-distance conversion (perspective divides,
`d = b / (ndc + a)`; orthographic recovers the distance from the NDC depth,
`d = (b - ndc) / a`) and the screen radius of a bounding sphere (perspective divides by
range, orthographic does not). Which one applies comes from `proj[2][3]`, not from a
separate flag that could disagree with the matrix. A caster that is completely hidden from
the light cannot change the shadow map, so dropping it is free by construction -- and the
measurement that says so is a texel-by-texel comparison of the shadow map with the test on
and off, not an inspection of the picture.

`VKENGINE_CULL_STATS` reports what each view rejected (`hiz_rejected`, one counter block
per view), and `VKENGINE_HIZ_VALIDATE` re-tests every rejection against the *current*
frame's pyramid with the same code: an instance the cull removed that the current depth
says was visible is reported as a false reject, and `false_rejects_unmoved` narrows that to
the instances that did not move and whose own footprint is not covered either. That check
is the reason the technique is trustworthy here rather than merely plausible -- it is what
found a sampler clamping the whole mip chain to level 1, and a pre-existing draw-command
bug where the instance -> slot table was indexed by a value that was already a slot (every
scene whose content is not static-first was drawing instances with other instances'
transforms). Measured at 50000 objects: the camera view rejects 76% of the instances that
pass its frustum and the three cascades reject 41% each, which takes the scene pass
8.86 -> 4.24 ms and the shadow pass 16.7 -> 10.7 ms; with the camera and the instances held
still, every rejection of both paths is confirmed by the current frame (0 false rejects).
Shadowing changes by 3 texels out of 12.6 million in the worst measured configuration
(50000 objects, orbiting camera) and by none at all when the camera is still. The 8
instances that flicker between frames are documented in docs/scene_architecture.md
stage 5, along with the two designs that would remove them.

HDR scene color flows through SSAO, TAA, bloom and ACES tonemapping. Exposure,
bloom, AO, contrast, saturation and sharpening are adjustable in the debug UI.
Albedo textures are sampled through sRGB formats (the normal map stays linear), and
exposure is applied exactly once, by the first bloom stage, before the highlight
threshold.

TAA reprojects the history along the motion vectors, clamps it to the 3x3
neighborhood of the current frame (in RGB; a YCoCg variance clip is not
implemented), and rejects it outright where the reprojected position sits at a
different depth (a disocclusion) or outside the viewport. Its feedback follows the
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
