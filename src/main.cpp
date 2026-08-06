#include "core/app.hpp"
#include "core/log.hpp"
#include "core/renderer.hpp"
#include "core/vk_context.hpp"

#include <spdlog/spdlog.h>

int main()
{
    using namespace vkengine;
    init_log();

    constexpr uint32_t k_width = 1280;
    constexpr uint32_t k_height = 720;
    App app(k_width, k_height, "vkengine");

    Context ctx;
    ctx.create("vkengine", /*enableValidation=*/true);

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (glfwCreateWindowSurface(ctx.instance(), app.window(), nullptr, &surface) != VK_SUCCESS)
    {
        spdlog::critical("Failed to create window surface");
        return 1;
    }
    ctx.set_surface(surface);
    ctx.init_device();

    Renderer renderer(ctx);
    if (!renderer.init(app))
    {
        spdlog::critical("Renderer initialization failed");
        return 1;
    }

    while (!app.should_close())
    {
        app.poll_events();
        renderer.draw_frame();
    }

    renderer.destroy(); // waits idle internally, then tears down all Vulkan objects
    ctx.destroy();
    return 0;
}
