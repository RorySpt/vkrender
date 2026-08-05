#include "core/app.hpp"
#include "core/log.hpp"
#include "core/renderer.hpp"
#include "core/vk_context.hpp"

#include <spdlog/spdlog.h>

int main()
{
    using namespace vkengine;
    initLog();

    constexpr uint32_t kWidth = 1280;
    constexpr uint32_t kHeight = 720;
    App app(kWidth, kHeight, "vkengine");

    Context ctx;
    ctx.create("vkengine", /*enableValidation=*/true);

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (glfwCreateWindowSurface(ctx.instance(), app.window(), nullptr, &surface) != VK_SUCCESS)
    {
        spdlog::critical("Failed to create window surface");
        return 1;
    }
    ctx.setSurface(surface);
    ctx.initDevice();

    Renderer renderer(ctx);
    if (!renderer.init(app))
    {
        spdlog::critical("Renderer initialization failed");
        return 1;
    }

    while (!app.shouldClose())
    {
        app.pollEvents();
        renderer.drawFrame();
    }

    renderer.destroy(); // waits idle internally, then tears down all Vulkan objects
    ctx.destroy();
    return 0;
}
