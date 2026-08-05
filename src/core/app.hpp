#pragma once

#include "core/vk_types.hpp"

#include <GLFW/glfw3.h>

namespace vkengine
{

// Owns the GLFW window and forwards input / resize state to the renderer.
class App
{
public:
    App(uint32_t width, uint32_t height, const char* title);
    ~App();

    App(const App&) = delete;
    App& operator=(const App&) = delete;

    bool shouldClose() const { return glfwWindowShouldClose(m_window); }
    void pollEvents() { glfwPollEvents(); }
    // True while the window is minimized/iconified (no drawable surface).
    bool iconified() const { return glfwGetWindowAttrib(m_window, GLFW_ICONIFIED) != 0; }

    GLFWwindow* window() const { return m_window; }
    VkExtent2D framebufferSize() const;
    float time() const { return static_cast<float>(glfwGetTime()); }

    struct Input
    {
        glm::dvec2 cursor{0.0, 0.0};
        glm::dvec2 cursorDelta{0.0, 0.0};
        double scroll = 0.0;
        bool leftButton = false;
    };
    const Input& input() const { return m_input; }
    void clearScroll() { m_input.scroll = 0.0; }

    bool wasResized() const { return m_resized; }
    void clearResized() { m_resized = false; }

private:
    static void framebufferResizeCallback(GLFWwindow* window, int width, int height);
    static void cursorPosCallback(GLFWwindow* window, double x, double y);
    static void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods);
    static void scrollCallback(GLFWwindow* window, double xoffset, double yoffset);

    GLFWwindow* m_window = nullptr;
    bool m_resized = false;
    bool m_firstCursor = true;
    Input m_input{};
};

} // namespace vkengine
