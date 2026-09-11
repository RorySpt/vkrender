#include "core/app.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/renderer.hpp"
#include "core/vk_context.hpp"

#include <spdlog/spdlog.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace
{

struct Options
{
    uint32_t max_frames = 0;
    bool visible = true;
    bool validation = true;
    bool require_validation = false;
    std::string graph_output;
    // Stress scene: 0 keeps the curated demo scene. See docs/architecture.md for
    // what each number exercises.
    uint32_t stress_objects = 0;
    uint32_t stress_lights = 0; // 0 = the demo scene's light count
};

void print_usage()
{
    std::puts("Usage: vkengine [--smoke-test] [--frames N] [--hidden] [--no-validation] "
              "[--require-validation] [--dump-render-graph FILE] [--stress N] [--stress-lights N]");
}

// Upper bound on --stress. The per-frame object SSBO is 208 bytes per object per
// frame in flight and every cull view gets its own indirect buffer, so an
// accidental extra digit is the difference between a benchmark and an out-of-memory
// abort.
constexpr uint32_t kMaxStressObjects = 50000;

bool parse_frame_count(const char* text, uint32_t& value)
{
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0 || parsed > UINT32_MAX)
        return false;
    value = static_cast<uint32_t>(parsed);
    return true;
}

bool parse_options(int argc, char** argv, Options& options)
{
    bool smoke_test = false;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--smoke-test") == 0)
        {
            smoke_test = true;
            options.visible = false;
            options.require_validation = true;
        }
        else if (std::strcmp(argv[i], "--frames") == 0)
        {
            if (++i >= argc || !parse_frame_count(argv[i], options.max_frames))
                return false;
        }
        else if (std::strcmp(argv[i], "--hidden") == 0)
        {
            options.visible = false;
        }
        else if (std::strcmp(argv[i], "--no-validation") == 0)
        {
            options.validation = false;
        }
        else if (std::strcmp(argv[i], "--require-validation") == 0)
        {
            options.require_validation = true;
        }
        else if (std::strcmp(argv[i], "--dump-render-graph") == 0)
        {
            if (++i >= argc)
                return false;
            options.graph_output = argv[i];
        }
        else if (std::strcmp(argv[i], "--stress") == 0)
        {
            if (++i >= argc || !parse_frame_count(argv[i], options.stress_objects) ||
                options.stress_objects > kMaxStressObjects)
            {
                return false;
            }
        }
        else if (std::strcmp(argv[i], "--stress-lights") == 0)
        {
            if (++i >= argc || !parse_frame_count(argv[i], options.stress_lights))
                return false;
        }
        else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0)
        {
            print_usage();
            std::exit(0);
        }
        else
        {
            return false;
        }
    }
    if (smoke_test && options.max_frames == 0)
        options.max_frames = 3;
    return !options.require_validation || options.validation;
}

} // namespace

int main(int argc, char** argv)
{
    using namespace vkengine;
    init_log();
    initialize_runtime_paths(argv[0]);

    Options options;
    if (!parse_options(argc, argv, options))
    {
        print_usage();
        return 2;
    }

    constexpr uint32_t k_width = 1280;
    constexpr uint32_t k_height = 720;
    App app(k_width, k_height, "vkengine", options.visible);

    Context ctx;
    ctx.create("vkengine", options.validation);
    // enable_validation() means "messages can actually be collected": Context
    // clears it when the debug messenger could not be created. Testing it here
    // keeps --smoke-test from reporting success while collecting nothing.
    if (options.require_validation && !ctx.enable_validation())
    {
        spdlog::critical("Validation is required for this run but is not active (layer missing or debug "
                         "messenger unavailable)");
        return 3;
    }
    spdlog::info("Validation active: {}", ctx.enable_validation() ? "yes" : "no");

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (glfwCreateWindowSurface(ctx.instance(), app.window(), nullptr, &surface) != VK_SUCCESS)
    {
        spdlog::critical("Failed to create window surface");
        return 1;
    }
    ctx.set_surface(surface);
    ctx.init_device();

    Renderer renderer(ctx);
    // Configure the stress scene before init() so the scene, geometry upload and
    // buffer sizing all happen once for the requested size.
    renderer.configure_stress_scene(options.stress_objects, options.stress_lights);
    if (!renderer.init(app))
    {
        spdlog::critical("Renderer initialization failed");
        return 1;
    }

    uint32_t rendered_frames = 0;
    while (!app.should_close() && (options.max_frames == 0 || rendered_frames < options.max_frames))
    {
        app.poll_events();
        renderer.draw_frame();
        ++rendered_frames;
    }

    const bool graph_written = options.graph_output.empty() || renderer.write_render_graph(options.graph_output);
    if (!graph_written)
        spdlog::error("Failed to write Render Graph to '{}'", options.graph_output);
    renderer.print_frame_statistics();
    renderer.destroy(); // waits idle internally, then tears down all Vulkan objects
    ctx.destroy();
    if (options.require_validation)
    {
        const uint32_t errors = ctx.validation_error_count();
        const uint32_t warnings = ctx.validation_warning_count();
        if (errors != 0)
        {
            spdlog::critical("Validation smoke test failed: {} error(s), {} warning(s)", errors, warnings);
            return 4;
        }
        spdlog::info("Validation smoke test passed: {} frame(s), {} warning(s), no errors, validation active: yes",
                     rendered_frames, warnings);
    }
    return graph_written ? 0 : 5;
}
