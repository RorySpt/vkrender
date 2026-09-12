#ifndef VKENGINE_SCENE_OBJECT_GLSL
#define VKENGINE_SCENE_OBJECT_GLSL

#include "scene_types.glsl"

// The per-instance record, at the set and binding every geometry pass binds it to.
//
// The struct itself lives in scene_types.glsl with the culling family's other layouts, so
// the compute cull that writes these records and the vertex stages that read them cannot
// drift apart -- which is the failure that file's header describes.
layout(set = 2, binding = 0) readonly buffer ObjectBuffer {
    ObjectData objects[];
} objectBuffer;

#endif // VKENGINE_SCENE_OBJECT_GLSL
