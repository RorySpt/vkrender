#pragma once

#include "core/vk_types.hpp"

#include <GLFW/glfw3.h>

namespace vkengine
{

// Owns the GLFW window and forwards input / resize state to the renderer.
class App
{
public:
    App(uint32_t width, uint32_t height, const char* title, bool visible = true);
    ~App();

    App(const App&) = delete;
    App& operator=(const App&) = delete;

    bool should_close() const { return glfwWindowShouldClose(window_); }
    void poll_events() { glfwPollEvents(); }
    // True while the window is minimized/iconified (no drawable surface).
    bool iconified() const { return glfwGetWindowAttrib(window_, GLFW_ICONIFIED) != 0; }

    GLFWwindow* window() const { return window_; }
    VkExtent2D framebuffer_size() const;
    float time() const { return static_cast<float>(glfwGetTime()); }

    struct Input
    {
        glm::dvec2 cursor{0.0, 0.0};
        glm::dvec2 cursor_delta{0.0, 0.0};
        double scroll = 0.0;
        bool left_button = false;
    };
    const Input& input() const { return input_; }
    void clear_scroll() { input_.scroll = 0.0; }

    // Returns this frame's accumulated input and resets the per-frame deltas.
    // cursor_delta and scroll accumulate across events, so a consumer that reads
    // input() without clearing them would keep applying the same motion forever
    // (the camera drifts after the user stops moving). Use this in the frame loop.
    Input consume_input()
    {
        Input snapshot = input_;
        input_.cursor_delta = glm::dvec2(0.0, 0.0);
        input_.scroll = 0.0;
        return snapshot;
    }

    bool was_resized() const { return resized_; }
    void clear_resized() { resized_ = false; }

private:
    static void framebuffer_resize_callback(GLFWwindow* window, int width, int height);
    static void cursor_pos_callback(GLFWwindow* window, double x, double y);
    static void mouse_button_callback(GLFWwindow* window, int button, int action, int mods);
    static void scroll_callback(GLFWwindow* window, double xoffset, double yoffset);

    GLFWwindow* window_ = nullptr;
    bool resized_ = false;
    bool first_cursor_ = true;
    Input input_{};
};

} // namespace vkengine
