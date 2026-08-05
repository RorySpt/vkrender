#include "core/app.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>

namespace vkengine
{

App::App(uint32_t width, uint32_t height, const char* title)
{
    if (glfwInit() != GLFW_TRUE)
    {
        spdlog::critical("glfwInit failed");
        std::abort();
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    m_window = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height), title, nullptr, nullptr);
    if (!m_window)
    {
        spdlog::critical("glfwCreateWindow failed");
        glfwTerminate();
        std::abort();
    }
    glfwSetWindowUserPointer(m_window, this);
    glfwSetFramebufferSizeCallback(m_window, framebufferResizeCallback);
    glfwSetCursorPosCallback(m_window, cursorPosCallback);
    glfwSetMouseButtonCallback(m_window, mouseButtonCallback);
    glfwSetScrollCallback(m_window, scrollCallback);
}

App::~App()
{
    if (m_window)
        glfwDestroyWindow(m_window);
    glfwTerminate();
}

VkExtent2D App::framebufferSize() const
{
    int w = 0, h = 0;
    glfwGetFramebufferSize(m_window, &w, &h);
    return {static_cast<uint32_t>(std::max(0, w)), static_cast<uint32_t>(std::max(0, h))};
}

void App::framebufferResizeCallback(GLFWwindow* window, int, int)
{
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (self)
        self->m_resized = true;
}

void App::cursorPosCallback(GLFWwindow* window, double x, double y)
{
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (!self)
        return;
    if (self->m_firstCursor)
    {
        self->m_firstCursor = false;
    }
    else
    {
        self->m_input.cursorDelta = glm::dvec2(x, y) - self->m_input.cursor;
    }
    self->m_input.cursor = {x, y};
}

void App::mouseButtonCallback(GLFWwindow* window, int button, int action, int)
{
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (!self)
        return;
    if (button == GLFW_MOUSE_BUTTON_LEFT)
    {
        self->m_input.leftButton = (action == GLFW_PRESS);
    }
}

void App::scrollCallback(GLFWwindow* window, double, double yoffset)
{
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (self)
        self->m_input.scroll += yoffset;
}

} // namespace vkengine
