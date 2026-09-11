#include "backend/camera.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace vkengine
{

void Camera::configure(const Params& params) { params_ = params; }

void Camera::orbit(float yawDelta, float pitchDelta)
{
    params_.yaw += yawDelta;
    params_.pitch += pitchDelta;
    // Stop just short of the poles: at exactly +-pi/2 the view direction and the
    // up vector become parallel and lookAt degenerates.
    params_.pitch = std::clamp(params_.pitch, -1.5f, 1.5f);
}

void Camera::dolly(float scrollDelta)
{
    params_.distance *= std::exp(-scrollDelta * 0.2f);
    params_.distance = std::clamp(params_.distance, 3.0f, 60.0f);
}

glm::vec3 Camera::eye() const
{
    const glm::vec3 dir{std::cos(params_.pitch) * std::sin(params_.yaw), std::sin(params_.pitch),
                        std::cos(params_.pitch) * std::cos(params_.yaw)};
    return params_.target + dir * params_.distance;
}

glm::mat4 Camera::view() const
{
    return glm::lookAt(eye(), params_.target, glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 Camera::proj(float aspect) const
{
    // Use Vulkan's zero-to-one depth range. The viewport has a downward Y axis, so
    // flip the projection's Y scale to keep an upright camera image.
    glm::mat4 proj = glm::perspectiveRH_ZO(glm::radians(params_.fov_degrees), aspect, params_.near_plane,
                                           params_.far_plane);
    proj[1][1] *= -1.0f;
    // TAA: subpixel jitter shifts the clip position (in NDC units).
    proj[2][0] += jitter_.x;
    proj[2][1] += jitter_.y;
    return proj;
}

} // namespace vkengine
