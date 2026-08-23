#include "core/app.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>

namespace vkengine
{

App::App(uint32_t width, uint32_t height, const char* title, bool visible)
{
    if (glfwInit() != GLFW_TRUE)
    {
        spdlog::critical("glfwInit failed");
        std::abort();
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
    window_ = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height), title, nullptr, nullptr);
    if (!window_)
    {
        spdlog::critical("glfwCreateWindow failed");
        glfwTerminate();
        std::abort();
    }
    glfwSetWindowUserPointer(window_, this);
    glfwSetFramebufferSizeCallback(window_, framebuffer_resize_callback);
    glfwSetCursorPosCallback(window_, cursor_pos_callback);
    glfwSetMouseButtonCallback(window_, mouse_button_callback);
    glfwSetScrollCallback(window_, scroll_callback);
}

App::~App()
{
    if (window_)
        glfwDestroyWindow(window_);
    glfwTerminate();
}

VkExtent2D App::framebuffer_size() const
{
    int w = 0, h = 0;
    glfwGetFramebufferSize(window_, &w, &h);
    return {static_cast<uint32_t>(std::max(0, w)), static_cast<uint32_t>(std::max(0, h))};
}

void App::framebuffer_resize_callback(GLFWwindow* window, int, int)
{
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (self)
        self->resized_ = true;
}

void App::cursor_pos_callback(GLFWwindow* window, double x, double y)
{
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (!self)
        return;
    if (self->first_cursor_)
    {
        self->first_cursor_ = false;
    }
    else
    {
        self->input_.cursor_delta = glm::dvec2(x, y) - self->input_.cursor;
    }
    self->input_.cursor = {x, y};
}

void App::mouse_button_callback(GLFWwindow* window, int button, int action, int)
{
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (!self)
        return;
    if (button == GLFW_MOUSE_BUTTON_LEFT)
    {
        self->input_.left_button = (action == GLFW_PRESS);
    }
}

void App::scroll_callback(GLFWwindow* window, double, double yoffset)
{
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(window));
    if (self)
        self->input_.scroll += yoffset;
}

} // namespace vkengine
