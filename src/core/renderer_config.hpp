#pragma once

// Renderer configuration: everything that describes *how* the frame is rendered,
// as opposed to *what* is in it.
//
// This is deliberately separate from the scene description. Camera placement, the
// directional light and the shadow quality are properties of a view, not of a
// world; keeping them in the scene file would make "load a different scene"
// silently reset the image quality, and would make an experiment like "1024 vs
// 2048 shadow map" require editing the scene rather than editing a config.
//
// Values live here rather than as member initialisers in Renderer so that a file
// or a command line can override them without recompiling.

#include <cstdint>

#include <glm/glm.hpp>

namespace vkengine
{

struct RendererConfig
{
    // ---- Camera -----------------------------------------------------------
    // An orbit camera: two angles and a distance around a target point.
    float camera_yaw = 0.16f;
    float camera_pitch = 0.16f;
    float camera_distance = 19.5f;
    glm::vec3 camera_target{0.0f, 2.35f, 0.0f};
    float camera_fov_degrees = 60.0f;
    float camera_near = 0.1f;
    float camera_far = 100.0f;

    // ---- Lighting ---------------------------------------------------------
    // The single directional light. Its direction is the vector *toward* the
    // light, normalized on use.
    glm::vec3 sun_direction{0.5f, 1.0f, 0.3f};
    glm::vec3 sun_color{1.0f, 0.98f, 0.94f};
    float sun_intensity = 1.0f;
    glm::vec3 ambient{0.16f, 0.18f, 0.22f};

    // ---- Shadows ----------------------------------------------------------
    uint32_t shadow_map_size = 2048;
    uint32_t shadow_cascades = 3;

    // ---- Presentation -----------------------------------------------------
    // Applied once by the first bloom stage, before the highlight threshold.
    float exposure = 1.55f;
    float bloom_intensity = 0.26f;
    float contrast = 1.04f;
    float saturation = 1.05f;
    float sharpen = 0.08f;
    // MSAA sample count, as a Vulkan sample-count bit value.
    uint32_t samples = 4;

    // Bounds the config a command line or (later) a config file may request, so a
    // typo cannot ask for a 0x0 shadow map or a sample count no device supports.
    // Returns a message describing the first problem, or nullptr when usable.
    const char* validate() const
    {
        // VkSampleCountFlagBits is a power of two. 3 in particular looks plausible
        // enough to be worth rejecting explicitly rather than truncating.
        switch (samples)
        {
            case 1:
            case 2:
            case 4:
            case 8:
            case 16:
            case 32:
            case 64:
                break;
            default:
                return "samples must be one of 1, 2, 4, 8, 16, 32, 64";
        }
        // The shadow extent must be a power of two: the cascade fit quantizes texels
        // against it, and an arbitrary extent would make that quantization unstable
        // as the camera moves.
        if (shadow_map_size < 256 || shadow_map_size > 8192 || (shadow_map_size & (shadow_map_size - 1)) != 0)
        {
            return "shadow_map_size must be a power of two in [256, 8192]";
        }
        // The scene shader samples exactly three cascades and blends between them by
        // the split depths, so a run with fewer layers would sample depth that was
        // never written. Rendering fewer is a shader change (skip the unused
        // cascades and renormalize the splits), not a configuration change -- and
        // VKENGINE_SHADOW_CASCADES remains available as the diagnostic for measuring
        // what each cascade costs, with the image knowingly wrong.
        if (shadow_cascades != 3)
        {
            return "shadow_cascades must be 3: the scene shader samples a fixed three-cascade "
                   "chain (use VKENGINE_SHADOW_CASCADES for the cost measurement)";
        }
        if (exposure <= 0.0f)
        {
            return "exposure must be positive";
        }
        if (camera_far <= camera_near)
        {
            return "camera_far must be greater than camera_near";
        }
        if (camera_fov_degrees <= 1.0f || camera_fov_degrees >= 179.0f)
        {
            return "camera_fov_degrees must be in (1, 179)";
        }
        return nullptr;
    }
};

} // namespace vkengine
