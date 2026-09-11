#pragma once

// The orbit camera. It is renderer state, not scene content: moving the camera
// does not change what the scene is, and a scene file should not be able to move
// it.
//
// The projection parameters are the single source of truth for the shadow cascade
// splits and the tiled-light cluster grid, which both have to agree with what
// proj() builds. They used to repeat the same literals in three files, so changing
// the FOV or the depth range silently desynchronized them.

#include <glm/glm.hpp>

namespace vkengine
{

class Camera
{
public:
    // Everything the camera needs, in one place, so a config file can set it without
    // the camera knowing where the values came from.
    struct Params
    {
        float yaw = 0.16f;
        float pitch = 0.16f;
        float distance = 19.5f;
        glm::vec3 target{0.0f, 2.35f, 0.0f};
        float fov_degrees = 60.0f;
        float near_plane = 0.1f;
        float far_plane = 100.0f;
    };

    void configure(const Params& params);

    void orbit(float yawDelta, float pitchDelta);
    void dolly(float scrollDelta);
    void set_jitter(glm::vec2 jitter) { jitter_ = jitter; }

    glm::mat4 view() const;
    glm::mat4 proj(float aspect) const;
    glm::vec3 eye() const;

    float fov_degrees() const { return params_.fov_degrees; }
    float near_plane() const { return params_.near_plane; }
    float far_plane() const { return params_.far_plane; }

private:
    Params params_{};
    glm::vec2 jitter_{0.0f, 0.0f}; // TAA subpixel jitter (NDC units)
};

} // namespace vkengine
