#ifndef VKENGINE_SCENE_TYPES_GLSL
#define VKENGINE_SCENE_TYPES_GLSL

// The buffer layouts the culling family of shaders share.
//
// One definition, included by every shader that reads these buffers, because the alternative
// is what happened the first time: cull.comp.glsl learned a new field in CullViewData and
// hiz_validate.comp.glsl kept the old struct, so the validation pass read the viewport out
// of the middle of a matrix and reported that every rejection was wrong. The C++ side has
// matching structs in core/frame_state.hpp; a field added on one side and not the other is
// still possible, but it now breaks every reader at once instead of one of them quietly.

struct ObjectData {
    mat4 model;
    mat4 prev_model;
    vec4 color;
    vec4 params;
    vec4 material;
    vec4 bounds;  // xyz = world center, w = world radius
    uint mesh_id;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MeshData {
    uvec4 counts;  // xyz = draw range, w = optional LOD mesh id
    vec4 bounds;   // xyz = local bounds centre, w = local bounds radius
};

struct CullViewData {
    vec4 planes[6];      // world space, xyz = inward normal, w = distance
    mat4 view_proj;      // the matrix the planes came from
    mat4 proj;           // the projection alone: its Z coefficients turn depth into distance
    vec4 viewport;       // xy = extent in pixels, z = 1 to run the occlusion estimate,
                         // w = the relative depth bias the occlusion test applies
};

// One instance's occlusion decision, as the decision pass leaves it for the next frame.
//
// `bits` has one bit per cull view: set means "this view's test proved the instance fully
// hidden, using this frame's own depth". `sphere` is what the proof is *about*: the world
// centre the decision was made at, and the radius it certified -- the instance's own radius
// plus a margin for where the instance can be one frame later. The cull pass applies a bit
// only while the instance's current sphere is still inside that one, because a certificate
// covers a region and this is how the region is written down.
//
// The margin is what separates "cull only what never moves" from "cull what moves too". A
// per-frame displacement is a property of the instance, so inflating by a multiple of it is
// a bound rather than a guess; requiring an exact transform (this guard's first version)
// threw away the decision of every instance that moved at all, which in the stress scene was
// worth 2.8 ms of the frame. The cost of the margin falls on the other side and is honest: a
// bigger certified sphere is a bigger screen rectangle, so instances that move a lot are
// harder to prove hidden.
struct HizDecision {
    uvec4 bits;
    vec4 sphere; // xyz = certified world centre, w = certified radius
};

// One entry of an indirect draw buffer: the layout of VkDrawIndexedIndirectCommand, which is
// also what the CPU writes when it builds the transparent list. It lives here rather than in
// each user because two shaders write it -- the cull pass appends the opaque draws, the
// transparent cull empties the entries a decision proved hidden -- and a struct that drifts
// between them is silently wrong field values rather than a compile error.
struct DrawCommand {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int vertexOffset;
    uint firstInstance;
};

#endif // VKENGINE_SCENE_TYPES_GLSL
