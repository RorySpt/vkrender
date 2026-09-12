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
#include <string>

#include <glm/glm.hpp>

namespace vkengine
{

// How the frame is shaded.
//
// Two complete paths share everything else in the renderer (the cull passes, the shadow
// cascades, the tiled lights, the IBL, TAA and the post chain); they differ in where the
// lighting is evaluated:
//
//   Forward   one pass shades and writes the same pixel, with MSAA for geometric edges.
//   Deferred  a G-Buffer records the surface once per pixel, and a fullscreen pass shades
//             it. Single-sample, relying on TAA for edges -- which is the trade the path
//             is chosen for: shading cost stops scaling with overdraw and with the number
//             of lights.
//
// Auto picks from the requested sample count, because that is the one input that decides
// which of the two is correct rather than merely faster: a G-Buffer is single-sample by
// construction (per-pixel material resolve), so "Auto + MSAA" is a forward request and
// "Auto + no MSAA" is a deferred one.
enum class RenderPath
{
    Auto,
    Forward,
    Deferred,
};

inline const char* render_path_name(RenderPath path)
{
    switch (path)
    {
        case RenderPath::Forward:
            return "forward";
        case RenderPath::Deferred:
            return "deferred";
        case RenderPath::Auto:
        default:
            return "auto";
    }
}

inline bool parse_render_path(const char* text, RenderPath& out)
{
    if (text == nullptr)
    {
        return false;
    }
    const std::string value(text);
    if (value == "auto")
    {
        out = RenderPath::Auto;
        return true;
    }
    if (value == "forward")
    {
        out = RenderPath::Forward;
        return true;
    }
    if (value == "deferred")
    {
        out = RenderPath::Deferred;
        return true;
    }
    return false;
}

// What the request resolved to, and why it is not what was asked for.
struct RenderPathChoice
{
    RenderPath path = RenderPath::Forward;
    uint32_t samples = 1;
    // Empty when the request was honoured exactly. The renderer logs this, so a fallback
    // is a line in the log rather than a silently different image.
    std::string note;
};

// Resolves a request against the device's largest supported sample count.
//
// Kept here, and free of Vulkan, so the rule is testable without a device: the value of
// this function is entirely in the cases where the request cannot be honoured, and those
// are the cases a GPU test would have to reach by finding hardware that cannot do
// something.
inline RenderPathChoice choose_render_path(RenderPath requested, uint32_t requested_samples, uint32_t max_samples)
{
    RenderPathChoice choice;
    const uint32_t device_max = max_samples == 0 ? 1u : max_samples;
    if (requested == RenderPath::Auto)
    {
        requested = requested_samples <= 1 ? RenderPath::Deferred : RenderPath::Forward;
    }

    if (requested == RenderPath::Deferred)
    {
        choice.path = RenderPath::Deferred;
        choice.samples = 1;
        if (requested_samples > 1)
        {
            choice.note =
                "the deferred path resolves materials once per pixel and leaves edges to TAA, "
                "so the requested " +
                std::to_string(requested_samples) + "-sample MSAA was not applied";
        }
        return choice;
    }

    choice.path = RenderPath::Forward;
    // An automatic sample count on the forward path means "as much MSAA as is worth having",
    // capped at 4: the forward path is the one that pays for geometric aliasing directly.
    const uint32_t desired = requested_samples == 0 ? 4u : requested_samples;
    choice.samples = desired < device_max ? desired : device_max;
    if (choice.samples != desired)
    {
        choice.note = "the device supports at most " + std::to_string(device_max) + "x MSAA, so the requested " +
            std::to_string(desired) + "x was reduced";
    }
    return choice;
}

// What the deferred resolve writes instead of the shaded image.
//
// A G-Buffer is invisible by construction -- the whole point is that it is consumed by a pass
// the artist never sees -- so "is the roughness channel right" has no answer from the finished
// frame. These views are that answer, and they are the reason the channels are worth storing
// separately at all.
enum class DebugView
{
    Final = 0,
    BaseColor, // the albedo, after the texture and the instance colour
    Normal, // the world normal, remapped from [-1,1] to [0,1] for display
    Roughness, // replicated across the channels so it is legible
    Metallic,
    Emission, // the unlit radiance of an emitter
    Depth, // linear view distance, scaled to the camera's far plane
    Ao, // the ambient occlusion factor before it scales the indirect term
    Count,
};

inline const char* debug_view_name(DebugView view)
{
    switch (view)
    {
        case DebugView::BaseColor:
            return "base-color";
        case DebugView::Normal:
            return "normal";
        case DebugView::Roughness:
            return "roughness";
        case DebugView::Metallic:
            return "metallic";
        case DebugView::Emission:
            return "emission";
        case DebugView::Depth:
            return "depth";
        case DebugView::Ao:
            return "ao";
        case DebugView::Final:
        default:
            return "final";
    }
}

inline bool parse_debug_view(const std::string& text, DebugView& out)
{
    for (uint32_t i = 0; i < static_cast<uint32_t>(DebugView::Count); ++i)
    {
        const DebugView candidate = static_cast<DebugView>(i);
        if (text == debug_view_name(candidate))
        {
            out = candidate;
            return true;
        }
    }
    return false;
}

// The views that only the deferred path can produce, because they read the G-Buffer. The others
// -- depth and the occlusion factor -- exist on both paths, but are drawn by the same pass, so a
// forward run reports them as unavailable too rather than showing something else.
inline bool debug_view_needs_gbuffer(DebugView view)
{
    switch (view)
    {
        case DebugView::BaseColor:
        case DebugView::Normal:
        case DebugView::Roughness:
        case DebugView::Metallic:
        case DebugView::Emission:
            return true;
        default:
            return false;
    }
}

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

    // ---- Render path ------------------------------------------------------
    // How the frame is shaded; see RenderPath. Auto resolves from the sample count below.
    RenderPath render_path = RenderPath::Auto;
    // What the resolve writes. DebugView::Final is the shaded image; anything else replaces it
    // with one of the G-Buffer channels, so a run with a debug view is not a frame anyone should
    // compare against a normal one.
    DebugView debug_view = DebugView::Final;
    // MSAA sample count as a Vulkan sample-count bit value, or 0 for "the path decides":
    // 4x on forward, 1x (no MSAA) on deferred. An explicit value above 1 is a forward
    // request, and asking for it together with an explicit deferred path is rejected
    // rather than quietly ignored -- the two describe different images.
    uint32_t samples = 0;

    // Bounds the config a command line or (later) a config file may request, so a
    // typo cannot ask for a 0x0 shadow map or a sample count no device supports.
    // Returns a message describing the first problem, or nullptr when usable.
    const char* validate() const
    {
        // VkSampleCountFlagBits is a power of two. 3 in particular looks plausible
        // enough to be worth rejecting explicitly rather than truncating. 0 is not a
        // sample count at all: it means "let the render path choose".
        if (render_path == RenderPath::Deferred && samples > 1)
        {
            return "render_path deferred shades once per pixel; pass --samples 1 (or render_path auto) "
                   "instead of a multisampled deferred request";
        }
        switch (samples)
        {
            case 0:
            case 1:
            case 2:
            case 4:
            case 8:
            case 16:
            case 32:
            case 64:
                break;
            default:
                return "samples must be 0 (let the render path choose) or one of 1, 2, 4, 8, 16, 32, 64";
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
