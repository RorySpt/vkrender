#include "core/app.hpp"
#include "core/env.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/renderer.hpp"
#include "core/vk_context.hpp"
#include "scene/model_probe.hpp"
#include "scene/scene_builder.hpp"
#include "scene/scene_file.hpp"

#include <spdlog/spdlog.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// The render path is named on the command line and resolved by the renderer, so this file only
// has to carry the request; the two names it touches are pulled in rather than qualifying every
// use.
using vkengine::DebugView;
using vkengine::parse_debug_view;
using vkengine::parse_render_path;
using vkengine::RenderPath;

namespace
{

struct Options
{
    uint32_t max_frames = 0;
    bool visible = true;
    bool validation = true;
    bool require_validation = false;
    std::string graph_output;
    // Scene source. `--scene` and `--stress` are mutually exclusive: both describe the
    // same thing (a SceneData) and accepting both would leave it ambiguous which one
    // the run rendered.
    std::string scene_file;
    std::string dump_scene;
    // Where to write the last rendered frame as a PNG. Capture is per-frame work (one
    // image copy), so it only happens when this is set.
    std::string screenshot;
    // Where to write the shadow map as a PNG: the live cascade layers stacked vertically,
    // each texel's depth as its raw 32-bit pattern. Two runs' dumps compare exactly, which
    // is what makes "the culling did not change the shadows" checkable.
    std::string dump_shadow_map;
    // And the camera view's depth, the counterpart for the camera's own occlusion decisions:
    // the same raw-float encoding, one image instead of a stack of layers.
    std::string dump_depth;
    // And the camera's Hi-Z pyramid: the decision pass's input.
    std::string dump_hiz;
    // And the camera's motion vectors. These are the other reader of the previous transform
    // the occlusion certificate is built from, and the one path neither the depth nor the
    // shadow dump can see: a stale transform shows up as motion nobody performed.
    std::string dump_velocity;
    // And the finished frame, tone-mapped and before the debug overlay: the ground truth for
    // anything that changes the draw list rather than the depth, where a wrong rejection
    // leaves every depth value intact.
    std::string dump_color;
    // Stress scene: 0 keeps the curated demo scene. See docs/architecture.md for
    // what each number exercises.
    uint32_t stress_objects = 0;
    uint32_t stress_lights = 0; // 0 = the demo scene's light count
    // Renderer configuration overrides. Zero means "keep the default", so the
    // configuration keeps a single source of truth for its own defaults.
    uint32_t shadow_map_size = 0;
    uint32_t shadow_cascades = 0;
    uint32_t samples = 0;
    float exposure = 0.0f;
    // Auto unless named, so the default stays the configuration's decision rather than this
    // file's.
    RenderPath render_path = RenderPath::Auto;
    // Which channel the deferred resolve writes instead of the shaded image.
    DebugView debug_view = DebugView::Final;
    // The small scene that exercises the hybrid path's decisions: mask, blend, emission, a
    // non-uniformly scaled normal-mapped instance and overlapping lights.
    bool hybrid_scene = false;
    // The resource root: where shaders/ and assets/ live. Empty means "find one".
    std::string root;
};

void print_usage()
{
    std::puts(
        "Usage: vkengine [--smoke-test] [--frames N] [--hidden] [--no-validation]\n"
        "                [--require-validation] [--dump-render-graph FILE]\n"
        "                [--scene FILE | --stress N [--stress-lights N]] [--dump-scene FILE]\n"
        "                [--shadow-map-size N] [--shadow-cascades N] [--samples N] [--exposure F]\n"
        "                [--root DIR] [--hybrid-scene] [--render-path auto|forward|deferred]\n"
        "                [--debug-view final|base-color|normal|roughness|metallic|emission|depth|ao]\n"
        "                [--screenshot FILE] [--dump-shadow-map FILE] [--dump-depth FILE] [--dump-hiz FILE]\n"
        "                [--dump-velocity FILE] [--dump-color FILE]");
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
        else if (std::strcmp(argv[i], "--render-path") == 0)
        {
            if (++i >= argc || !parse_render_path(argv[i], options.render_path))
                return false;
        }
        else if (std::strcmp(argv[i], "--debug-view") == 0)
        {
            if (++i >= argc || !parse_debug_view(argv[i], options.debug_view))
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
        else if (std::strcmp(argv[i], "--root") == 0)
        {
            if (++i >= argc)
                return false;
            options.root = argv[i];
        }
        else if (std::strcmp(argv[i], "--hybrid-scene") == 0)
        {
            options.hybrid_scene = true;
        }
        else if (std::strcmp(argv[i], "--scene") == 0)
        {
            if (++i >= argc)
                return false;
            options.scene_file = argv[i];
        }
        else if (std::strcmp(argv[i], "--screenshot") == 0)
        {
            if (++i >= argc)
                return false;
            options.screenshot = argv[i];
        }
        else if (std::strcmp(argv[i], "--dump-scene") == 0)
        {
            if (++i >= argc)
                return false;
            options.dump_scene = argv[i];
        }
        else if (std::strcmp(argv[i], "--dump-shadow-map") == 0)
        {
            if (++i >= argc)
                return false;
            options.dump_shadow_map = argv[i];
        }
        else if (std::strcmp(argv[i], "--dump-depth") == 0)
        {
            if (++i >= argc)
                return false;
            options.dump_depth = argv[i];
        }
        else if (std::strcmp(argv[i], "--dump-hiz") == 0)
        {
            if (++i >= argc)
                return false;
            options.dump_hiz = argv[i];
        }
        else if (std::strcmp(argv[i], "--dump-velocity") == 0)
        {
            if (++i >= argc)
                return false;
            options.dump_velocity = argv[i];
        }
        else if (std::strcmp(argv[i], "--dump-color") == 0)
        {
            if (++i >= argc)
                return false;
            options.dump_color = argv[i];
        }
        else if (std::strcmp(argv[i], "--shadow-map-size") == 0)
        {
            if (++i >= argc || !parse_frame_count(argv[i], options.shadow_map_size))
                return false;
        }
        else if (std::strcmp(argv[i], "--shadow-cascades") == 0)
        {
            if (++i >= argc || !parse_frame_count(argv[i], options.shadow_cascades))
                return false;
        }
        else if (std::strcmp(argv[i], "--samples") == 0)
        {
            if (++i >= argc || !parse_frame_count(argv[i], options.samples))
                return false;
        }
        else if (std::strcmp(argv[i], "--exposure") == 0)
        {
            if (++i >= argc)
                return false;
            errno = 0;
            char* end = nullptr;
            options.exposure = std::strtof(argv[i], &end);
            if (errno != 0 || end == argv[i] || *end != '\0' || options.exposure <= 0.0f)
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
    // One scene, from one source. Two sources would make the run's content depend on
    // argument order, which is not something a benchmark should have to specify.
    if (!options.scene_file.empty() && options.stress_objects > 0)
    {
        std::puts("--scene and --stress are mutually exclusive");
        return false;
    }
    return !options.require_validation || options.validation;
}

} // namespace

int main(int argc, char** argv)
{
    using namespace vkengine;
    init_log();

    Options options;
    if (!parse_options(argc, argv, options))
    {
        print_usage();
        return 2;
    }

    // The command line wins over the environment, and both win over the search. An explicit root
    // that is not usable is an error rather than a hint: continuing would load whatever the search
    // found instead, which is the state the single root exists to make impossible.
    std::string root = options.root;
    if (root.empty())
    {
        if (const char* from_env = std::getenv("VKENGINE_ROOT"))
        {
            root = from_env;
        }
    }
    if (!initialize_runtime_paths(argv[0], root))
    {
        return 1;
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
        spdlog::critical(
            "Validation is required for this run but is not active (layer missing or debug "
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

    // Renderer configuration: defaults, then the command-line overrides. Kept
    // separate from the scene so that "render this scene with a smaller shadow map"
    // is one flag rather than an edit to the scene.
    RendererConfig config;
    if (options.shadow_map_size > 0)
        config.shadow_map_size = options.shadow_map_size;
    if (options.shadow_cascades > 0)
        config.shadow_cascades = options.shadow_cascades;
    if (options.samples > 0)
        config.samples = options.samples;
    config.render_path = options.render_path;
    config.debug_view = options.debug_view;
    if (options.exposure > 0.0f)
        config.exposure = options.exposure;
    // The camera's fixed angles, from the environment rather than from a flag: they are not a
    // setting, they are how a measurement is taken from a second viewpoint without a mouse.
    //
    // They matter more than they look. The stress scene is a grid of identical spheres, so
    // whether any two surfaces land on *exactly* the same depth is a property of the angle --
    // and that is the only thing that can change a pixel's colour while leaving the depth buffer
    // byte-identical: of two coincident surfaces the drawn one wins, so culling one of them
    // changes the colour and not the depth. Measured with --dump-color on the frozen 50000 scene,
    // occlusion culling on against off: 690 differing texels at the default 0.16/0.16, 29 at
    // yaw 0, 7 at yaw 1.2 with the default pitch, 870 at yaw 1.2 with pitch 0. See the README's
    // section on the colour dump.
    config.camera_yaw = env_float("VKENGINE_CAMERA_YAW", config.camera_yaw);
    config.camera_pitch = env_float("VKENGINE_CAMERA_PITCH", config.camera_pitch);
    if (const char* error = config.validate())
    {
        spdlog::critical("Invalid renderer configuration: {}", error);
        return 2;
    }
    renderer.set_config(config);

    // One scene, from whichever source was asked for. A scene built in code and a
    // scene loaded from a file both produce the same SceneData, and the renderer
    // consumes only that; this is the only place that knows which was used.
    if (!options.scene_file.empty())
    {
        const SceneLoadResult loaded = load_scene_file(options.scene_file);
        for (const SceneDiagnostic& warning : loaded.warnings)
        {
            spdlog::warn("{}", warning.format());
        }
        for (const SceneDiagnostic& error : loaded.errors)
        {
            spdlog::error("{}", error.format());
        }
        if (!loaded.ok())
        {
            return 6;
        }
        spdlog::info("Scene loaded from '{}': {} instances, {} lights", options.scene_file,
                     loaded.scene.instances.size(), loaded.scene.lights.size());
        renderer.set_scene(loaded.scene);
    }
    else
    {
        // The builders need to know what the backend can supply; SceneContentInfo
        // injects that instead of the builder reaching for the backend.
        SceneContentInfo content;
        content.procedural_textures = ProceduralTexture::Count;
        // The built-in model's contents are probed rather than assumed. A count written here by
        // hand is a second copy of what the file holds and goes stale the moment the asset is
        // replaced -- which is what the previous "1 mesh, 1 texture" was, and it silently limited
        // every generated scene to the first primitive of whatever was loaded.
        SceneContentInfo::Model builtin;
        std::string probe_error;
        if (!probe_model(asset_directory() / "sphere.glb", std::string(), builtin, probe_error))
        {
            spdlog::critical("{}", probe_error);
            return 6;
        }
        spdlog::info("Built-in model: {} primitives, {} textures", builtin.meshes, builtin.textures.size());
        content.models.push_back(std::move(builtin));

        if (options.stress_objects > 0)
        {
            renderer.set_scene(build_stress_scene_data(content, options.stress_objects, options.stress_lights));
        }
        else if (options.hybrid_scene)
        {
            renderer.set_scene(build_hybrid_scene_data(content));
        }
        else
        {
            renderer.set_scene(build_demo_scene_data(content));
        }
    }

    if (!renderer.init(app))
    {
        spdlog::critical("Renderer initialization failed: {}", renderer.last_error());
        // init() may have created some of its Vulkan objects before failing, so tear
        // down before returning: letting the destructor run against a half-built
        // renderer is how a rejected scene turns into a cascade of descriptor errors.
        renderer.destroy();
        ctx.destroy();
        return 1;
    }

    // Written after init() so the dump contains what the renderer actually built,
    // not what the caller asked for: if the two ever diverge, the export shows it.
    if (!options.dump_scene.empty())
    {
        std::string error;
        if (!save_scene_file(options.dump_scene, renderer.scene_data(), error))
        {
            spdlog::error("Failed to write scene to '{}': {}", options.dump_scene, error);
            return 7;
        }
        spdlog::info("Scene written to '{}'", options.dump_scene);
    }

    renderer.request_capture(options.screenshot);
    renderer.request_shadow_map_dump(options.dump_shadow_map);
    renderer.request_depth_dump(options.dump_depth);
    renderer.request_hiz_dump(options.dump_hiz);
    renderer.request_velocity_dump(options.dump_velocity);
    renderer.request_color_dump(options.dump_color);
    uint32_t rendered_frames = 0;
    while (!app.should_close() && (options.max_frames == 0 || rendered_frames < options.max_frames))
    {
        app.poll_events();
        renderer.draw_frame();
        ++rendered_frames;
    }

    // Before the renderer tears its Vulkan objects down: the pixels live in a staging
    // buffer, and reading them needs the device.
    if (!options.screenshot.empty())
    {
        std::string error;
        if (!renderer.save_capture(error))
        {
            spdlog::error("Failed to write screenshot to '{}': {}", options.screenshot, error);
            renderer.destroy();
            ctx.destroy();
            return 8;
        }
    }

    if (!options.dump_shadow_map.empty())
    {
        std::string error;
        if (!renderer.save_shadow_map_dump(error))
        {
            spdlog::error("Failed to write shadow map to '{}': {}", options.dump_shadow_map, error);
            renderer.destroy();
            ctx.destroy();
            return 9;
        }
    }

    if (!options.dump_depth.empty())
    {
        std::string error;
        if (!renderer.save_depth_dump(error))
        {
            spdlog::error("Failed to write depth to '{}': {}", options.dump_depth, error);
            renderer.destroy();
            ctx.destroy();
            return 10;
        }
    }

    if (!options.dump_hiz.empty())
    {
        std::string error;
        if (!renderer.save_hiz_dump(error))
        {
            spdlog::error("Failed to write the Hi-Z pyramid to '{}': {}", options.dump_hiz, error);
            renderer.destroy();
            ctx.destroy();
            return 11;
        }
    }

    if (!options.dump_velocity.empty())
    {
        std::string error;
        if (!renderer.save_velocity_dump(error))
        {
            spdlog::error("Failed to write the motion vectors to '{}': {}", options.dump_velocity, error);
            renderer.destroy();
            ctx.destroy();
            return 12;
        }
    }

    if (!options.dump_color.empty())
    {
        std::string error;
        if (!renderer.save_color_dump(error))
        {
            spdlog::error("Failed to write the frame to '{}': {}", options.dump_color, error);
            renderer.destroy();
            ctx.destroy();
            return 13;
        }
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
