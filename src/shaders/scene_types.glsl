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
    mat4 prev_view_proj; // one frame earlier, for where the previous frame drew an instance
    vec4 viewport;       // xy = extent in pixels, z = 1 to run the occlusion tests,
                         // w = the relative depth bias they apply
};

#endif // VKENGINE_SCENE_TYPES_GLSL
