#ifndef VKENGINE_BINDLESS_GLSL
#define VKENGINE_BINDLESS_GLSL

// The bindless texture array, at the set and binding the renderer writes it to.
//
// The array bound is a macro the C++ side injects from kBindlessTextureCount, so the
// descriptor array and this declaration cannot drift apart.
layout(set = 0, binding = 0) uniform sampler2D uTextures[kBindlessTextureCount];

#endif // VKENGINE_BINDLESS_GLSL
