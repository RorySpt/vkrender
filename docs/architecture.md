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

It runs in parallel with the runtime's own `SceneObject` arrays rather than replacing
them: `tests/test_scene_builder.cpp` reproduces the handwritten builders and
compares every field of every instance and light against the IR equivalents
(maximum deviation 0 across 1423 fields for the gallery and 140359 for the stress
scene at 5005 objects). Only once that holds does the runtime switch over.

The builders take a `SceneContentInfo` describing what the backend can supply
(procedural texture count, where the loaded model's textures and meshes land)
instead of reaching for the backend, which is what keeps the whole layer testable
without a device.

## Renderer data flow

Scene instances live in host-visible per-frame SSBOs. The cull compute pass tests
bounding spheres against one frustum per view and emits indexed indirect commands:
the camera view (LOD-selecting, feeding the opaque and transparent draws) plus one
view per shadow cascade, which culls against the light frustum and always uses
full-detail geometry. Tiled light lists are built by compute and consumed by the
scene fragment shader.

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
