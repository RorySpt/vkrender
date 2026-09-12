#include "core/renderer.hpp"

#include "core/env.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/screenshot.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <filesystem>
#include <fstream>

constexpr const char* kPassNames[] = {"cull",
                                      "transparentCull",
                                      "cluster",
                                      "shadow",
                                      "sky",
                                      "gbuffer",
                                      "forwardDepth",
                                      "ssao",
                                      "deferredLighting",
                                      "forwardColor",
                                      "transparent",
                                      "depthCopy",
                                      "hizBuild",
                                      "hizDecide",
                                      "taa",
                                      "bloom",
                                      "post",
                                      "ui"};

// The overlay indexes kPassNames by the pass's timestamp slot, which follows
// build_graph()'s registration order and therefore PassId. Pin the mapping at
// compile time so reordering either the enum or the array cannot silently relabel
// the profiler rows.
static_assert(std::size(kPassNames) == static_cast<size_t>(vkengine::PassId::Count),
              "kPassNames must list every PassId");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::Shadow)]) == "shadow");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::GBuffer)]) == "gbuffer");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::DeferredLighting)]) ==
              "deferredLighting");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::Transparent)]) == "transparent");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::DepthCopy)]) == "depthCopy");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::HiZBuild)]) == "hizBuild");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::HiZDecide)]) == "hizDecide");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::Taa)]) == "taa");
static_assert(std::string_view(kPassNames[static_cast<size_t>(vkengine::PassId::Ui)]) == "ui");

constexpr const char* kShaderFiles[] = {"geometry.vert.glsl",
                                        "scene.frag.glsl",
                                        "mask_discard.frag.glsl",
                                        "gbuffer.frag.glsl",
                                        "deferred_lighting.frag.glsl",
                                        "shadow.vert.glsl",
                                        "post.vert.glsl",
                                        "post.frag.glsl",
                                        "cull.comp.glsl",
                                        "cluster.comp.glsl",
                                        "sky.vert.glsl",
                                        "sky_far.vert.glsl",
                                        "sky.frag.glsl",
                                        "taa.vert.glsl",
                                        "taa.frag.glsl",
                                        "ssao.frag.glsl",
                                        "ssao_blur.frag.glsl",
                                        "bloom_down.frag.glsl",
                                        "bloom_up.frag.glsl",
                                        "transparent.frag.glsl",
                                        "depth_copy.frag.glsl",
                                        "hiz_build.comp.glsl",
                                        "hiz_decide.comp.glsl",
                                        "transparent_cull.comp.glsl"};

namespace vkengine
{

Renderer::Renderer(Context& ctx) : ctx_(ctx), graph_(ctx, pool_) {}

Renderer::~Renderer() { destroy(); }

bool Renderer::write_render_graph(const std::filesystem::path& path) const
{
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << graph_.to_dot();
    return static_cast<bool>(output);
}

bool Renderer::init(App& app)
{
    app_ = &app;

    // The cull pass needs a 192-byte push-constant range, and the specification only
    // guarantees 128. Checking here turns "the device cannot do this" into a message
    // instead of a pipeline-creation failure several hundred lines later.
    {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(ctx_.physical_device(), &properties);
        if (properties.limits.maxPushConstantsSize < CullPass::kPushConstantSize)
        {
            last_error_ = fmt::format("device maxPushConstantsSize is {} but the cull pass needs {}",
                                      properties.limits.maxPushConstantsSize, CullPass::kPushConstantSize);
            return false;
        }
    }

    // Output formats. These are the ones every pass and the graph were built
    // against; they are not configurable because the pass pipelines hardcode them.
    state_.color_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    state_.depth_format = VK_FORMAT_D32_SFLOAT;
    state_.velocity_format = VK_FORMAT_R16G16_SFLOAT;
    state_.ao_format = VK_FORMAT_R8_UNORM;

    // Which of the two paths this run takes, and at what sample count.
    //
    // Resolved here, against the device, before anything is sized from it: the sample count
    // decides which attachments exist and the path decides which passes declare anything, and a
    // value settled after those decisions would be a value nothing honoured. The rule itself
    // lives in renderer_config.hpp, where it can be tested without a device -- its whole point is
    // the cases where the request cannot be granted, and those are exactly the cases hardware
    // would have to be hunted for to reach here.
    {
        VkPhysicalDeviceProperties device_properties{};
        vkGetPhysicalDeviceProperties(ctx_.physical_device(), &device_properties);
        const VkSampleCountFlags color_counts = device_properties.limits.framebufferColorSampleCounts;
        uint32_t max_samples = 1;
        for (const uint32_t candidate : {32u, 16u, 8u, 4u, 2u})
        {
            if ((color_counts & candidate) != 0)
            {
                max_samples = candidate;
                break;
            }
        }

        // A format is usable as a G-Buffer target when it can be rendered to and sampled from;
        // both are required, and the check is the same one the descriptor write would fail on.
        const auto gbuffer_format_supported = [this](VkFormat format)
        {
            VkFormatProperties format_properties{};
            vkGetPhysicalDeviceFormatProperties(ctx_.physical_device(), format, &format_properties);
            const VkFormatFeatureFlags required =
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
            return (format_properties.optimalTilingFeatures & required) == required;
        };
        const bool gbuffer_supported = gbuffer_format_supported(state_.gbuffer_base_format) &&
            gbuffer_format_supported(state_.gbuffer_surface_format) &&
            gbuffer_format_supported(state_.gbuffer_emission_format);

        const RenderPathChoice choice = choose_render_path(config_.render_path, config_.samples, max_samples);
        render_path_ = choice.path;
        resolved_samples_ = choice.samples;
        if (!choice.note.empty())
        {
            spdlog::warn("Render path: {}", choice.note);
        }
        if (render_path_ == RenderPath::Deferred && !gbuffer_supported)
        {
            if (config_.render_path == RenderPath::Deferred)
            {
                last_error_ =
                    "render_path deferred was requested but this device cannot render to and sample the "
                    "G-Buffer formats";
                return false;
            }
            // Auto falls back rather than failing: the request was for "the best path this device
            // can take", and this is the answer.
            render_path_ = RenderPath::Forward;
            resolved_samples_ = max_samples < 4u ? max_samples : 4u;
            spdlog::warn(
                "Render path: the deferred path needs render-and-sample G-Buffer formats this device does "
                "not offer; falling back to forward at {}x MSAA",
                resolved_samples_);
        }
        spdlog::info("Render path: {} at {} sample{}", render_path_name(render_path_), resolved_samples_,
                     resolved_samples_ == 1 ? "" : "s");
    }

    // A G-Buffer view needs a G-Buffer. The forward path has none, and the alternatives are a
    // wrong image or no image; this picks the second and says so.
    if (render_path_ == RenderPath::Forward && debug_view_needs_gbuffer(config_.debug_view))
    {
        spdlog::warn(
            "Debug view '{}' reads the G-Buffer, which the forward path does not record; showing the "
            "shaded image instead",
            debug_view_name(config_.debug_view));
        config_.debug_view = DebugView::Final;
    }

    // Presentation state comes from the configuration, so "run this scene at a
    // different exposure / shadow resolution" is a config change, not a recompile.
    // Exposure is applied once, by the first bloom stage; albedo textures are sampled
    // through sRGB formats and decoded to linear, which is why the default is above 1.
    state_.samples = static_cast<VkSampleCountFlagBits>(resolved_samples_);
    state_.exposure = config_.exposure;
    state_.bloom_intensity = config_.bloom_intensity;
    state_.contrast = config_.contrast;
    state_.saturation = config_.saturation;
    // VKENGINE_SHARPEN overrides the unsharp mask's amount; 0 turns it off. It is a diagnostic:
    // an unsharp mask rings at a step edge, and a silhouette is a step, so this is how the edge
    // the mask adds is separated from the edge the temporal pass leaves behind.
    state_.sharpen = env_float("VKENGINE_SHARPEN", config_.sharpen);

    Camera::Params camera_params{};
    camera_params.yaw = config_.camera_yaw;
    camera_params.pitch = config_.camera_pitch;
    // VKENGINE_CAMERA_DISTANCE reaches the same viewpoint a mouse drag would, without a mouse.
    // The far end of the range is what matters here: the cascades cover the same frustum slice
    // wherever the camera stands, so pulling back does not change the texel size -- it changes
    // how much of the scene that texel covers, and therefore what a rejection decided from it is
    // worth.
    camera_params.distance = env_float("VKENGINE_CAMERA_DISTANCE", config_.camera_distance);
    camera_params.target = config_.camera_target;
    camera_params.fov_degrees = config_.camera_fov_degrees;
    camera_params.near_plane = config_.camera_near;
    camera_params.far_plane = config_.camera_far;
    camera_.configure(camera_params);

    // How many cascades the shading path assumes. Fixed: the scene shader samples a
    // three-cascade chain and blends by the split depths, so the map has to be treated
    // as fully written. RendererConfig::validate() rejects any other value.
    active_shadow_cascades_ = kMaxShadowCascades;
    // How many are actually rendered. Equal to the above unless the diagnostic override
    // asks for fewer, in which case the skipped layers keep stale depth: the frame is
    // knowingly wrong and the per-cascade cost is what the run is measuring. This is
    // the override that produced the "shadow cost is linear in cascade count" numbers
    // in README.
    rendered_shadow_cascades_ = active_shadow_cascades_;
    const std::string cascade_override = read_env("VKENGINE_SHADOW_CASCADES");
    if (!cascade_override.empty())
    {
        const int requested = std::atoi(cascade_override.c_str());
        rendered_shadow_cascades_ =
            static_cast<uint32_t>(std::clamp(requested, 0, static_cast<int>(kMaxShadowCascades)));
        spdlog::info(
            "Shadow cascades rendered overridden to {} by VKENGINE_SHADOW_CASCADES (the image is wrong by "
            "design; the pass timing is the measurement)",
            rendered_shadow_cascades_);
    }

    state_.cull_view_count = 1 + active_shadow_cascades_;
    state_.shadow_cascade_count = active_shadow_cascades_;
    state_.rendered_shadow_cascades = rendered_shadow_cascades_;
    // The shadow map's side, from the single place that decides it. The shadow pass publishes
    // it, the light projections are fitted to it, and the cascade pyramids are sized from it.
    state_.shadow_map_size = config_.shadow_map_size;

    // Occlusion rejection is on by default: it is the point of the pyramid. The switch
    // exists so a run with it off is one flag away, which is what makes "the picture did
    // not change" and "the draw list shrank" two measurements of the same code. The
    // decisions are still computed and written either way.
    hiz_enabled_ = read_env("VKENGINE_NO_HIZ").empty();
    // The cascade views have their own switch, because the two paths answer different
    // questions and their costs land in different passes: attributing a change in the
    // shadow pass to the cascade decisions needs the camera's left exactly as it was.
    hiz_cascades_enabled_ = hiz_enabled_ && read_env("VKENGINE_NO_HIZ_CASCADE").empty();
    spdlog::info("Hi-Z occlusion decisions: {}{}", hiz_enabled_ ? "on" : "off (computed, not applied)",
                 hiz_enabled_ ? (hiz_cascades_enabled_ ? " (camera + shadow cascades)" : " (camera only)") : "");

    if (!create_swapchain())
        return false;
    create_present_semaphores();
    pool_.init(ctx_);
    if (!scene_.init(ctx_))
        return false;
    // Before apply_scene_data: that builds the content info the texture resolver is given, and it
    // has to describe what each model supplies.
    if (!load_scene_models())
    {
        return false;
    }
    // Kick off an async stream of a second copy of the model; it decodes on a
    // worker thread while the main thread finishes init (swapchain, IBL, shader
    // compile), then is merged into the scene geometry below.
    // VKENGINE_NO_STREAM skips the asynchronous mesh stream.
    //
    // It is a determinism switch, not an optimization: the decode finishes on a worker thread, so
    // *when* the streamed instances join the scene depends on scheduling, and two runs of the same
    // command can differ by a few thousand pixels because one of them had the spheres a frame
    // earlier. Comparing two runs' images -- which is how an optimization or a fallback is shown
    // to be equivalent -- needs that gone first.
    if (!env_enabled("VKENGINE_NO_STREAM"))
    {
        stream_job_id_ = asset_loader_.enqueue((asset_directory() / "sphere.glb").string());
    }
    ibl_.init(ctx_);
    create_shadow_map();
    create_depth_copy();
    create_hiz_pyramids();

    // Turn the scene description into the runtime representation before anything
    // sizes itself against the instance list.
    if (!apply_scene_data())
    {
        return false;
    }

    if (!create_descriptors())
    {
        return false;
    }
    create_cluster_buffers();
    create_dynamic_buffers();
    stream_async_meshes();
    build_geometry();
    build_mesh_data();
    create_object_buffers();
    create_hiz_decisions();
    create_passes();
    create_frames();
    init_im_gui();
    return true;
}

SceneContentInfo Renderer::content_info() const
{
    SceneContentInfo info;
    info.procedural_textures = static_cast<uint32_t>(scene_.texture_count());
    info.models.resize(models_.size());
    for (size_t m = 0; m < models_.size(); ++m)
    {
        SceneContentInfo::Model& out = info.models[m];
        out.path = model_paths_[m];
        out.meshes = static_cast<uint32_t>(models_[m].primitive_records().size());
        out.textures.resize(models_[m].textures().size());
        for (size_t t = 0; t < out.textures.size(); ++t)
        {
            // The loader decodes an albedo as sRGB and data (normal) maps as linear; the scene
            // description only needs to know which, so a file could describe the same model
            // without loading it.
            out.textures[t].role = SceneContentInfo::ModelTexture::Role::Color;
        }
        out.base_color_texture = -1;
        for (const Material& material : models_[m].materials())
        {
            if (material.base_color_tex >= 0.0f)
            {
                out.base_color_texture = static_cast<int32_t>(material.base_color_tex);
                break;
            }
        }
    }
    return info;
}

bool Renderer::load_scene_models()
{
    model_paths_.clear();
    model_index_.clear();
    // Every distinct glTF the scene names, in the order the scene first names it. That order is
    // what the mesh ids and the texture slots are laid out in, so it cannot be a map's order.
    for (const MeshDesc& mesh : scene_data_.meshes)
    {
        if (mesh.source != MeshDesc::Source::Model)
        {
            continue;
        }
        if (model_index_.find(mesh.model_path) == model_index_.end())
        {
            model_index_[mesh.model_path] = static_cast<uint32_t>(model_paths_.size());
            model_paths_.push_back(mesh.model_path);
        }
    }
    // A scene that names none still gets the built-in model: the demo and stress builders address
    // it without a path, and so does a scene written before models were addressable.
    if (model_paths_.empty())
    {
        model_index_[std::string()] = 0;
        model_paths_.push_back(std::string());
    }

    models_.resize(model_paths_.size());
    for (size_t m = 0; m < model_paths_.size(); ++m)
    {
        const std::filesystem::path file =
            model_paths_[m].empty() ? asset_directory() / "sphere.glb" : asset_directory() / model_paths_[m];
        if (!models_[m].load_from_file(ctx_, file.string()))
        {
            last_error_ = "failed to load model '" + file.string() + "'";
            return false;
        }
        spdlog::info("Model '{}': {} primitives, {} textures",
                     model_paths_[m].empty() ? std::string("(built-in)") : model_paths_[m],
                     models_[m].primitive_records().size(), models_[m].textures().size());
    }
    return true;
}

bool Renderer::set_scene(SceneData scene)
{
    scene_data_ = std::move(scene);
    return true;
}

bool Renderer::apply_scene_data()
{
    // The content info describes what the backend can supply, which is what the
    // builders that produced scene_data_ were given. It is rebuilt here rather than
    // stored so that a scene loaded from a file is checked against the backend that
    // will actually render it.
    const SceneContentInfo content = content_info();
    if (scene_data_.meshes.empty() && scene_data_.instances.empty())
    {
        // A caller that never set a scene gets the curated gallery, which is what
        // running the binary with no arguments has always done.
        scene_data_ = build_demo_scene_data(content);
    }

    std::vector<std::string> errors;
    if (!scene_manager_.apply(scene_data_, [this](const TextureRef& ref) { return resolve_texture_slot(ref); }, errors))
    {
        for (const std::string& error : errors)
        {
            spdlog::error("Scene rejected: {}", error);
        }
        // A scene that cannot be represented is a startup failure, not something to
        // continue from with a partial scene: the renderer would then draw a world
        // that does not match the file it was given.
        last_error_ = errors.empty() ? "scene rejected" : errors.front();
        return false;
    }
    spdlog::info("Scene applied: {} instances ({} static, {} dynamic), {} lights, {} meshes, {} materials",
                 scene_manager_.instance_count(), scene_manager_.static_count(), scene_manager_.dynamic_count(),
                 scene_manager_.light_count(), scene_manager_.mesh_count(), scene_data_.materials.size());
    static_instance_count_ = scene_manager_.static_count();
    dynamic_instance_count_ = scene_manager_.dynamic_count();
    // The spatial split is reported once per scene rather than per frame: whether it is
    // useful depends on how the content is distributed, not on what a frame does.
    spdlog::info("STAT_CHUNKS {}", scene_manager_.chunk_histogram());

    return true;
}

int32_t Renderer::resolve_texture_slot(const TextureRef& ref) const
{
    switch (ref.source)
    {
        case TextureRef::Source::Procedural:
            if (ref.index >= ProceduralTexture::Count)
            {
                return -1;
            }
            return procedural_texture_slot(static_cast<ProceduralTexture::Id>(ref.index));
        case TextureRef::Source::Model:
        {
            // The path names the glTF, and an empty one means the built-in model.
            const auto found = model_index_.find(ref.path);
            if (found == model_index_.end())
            {
                return -1;
            }
            const uint32_t which = found->second;
            if (ref.index >= models_[which].textures().size())
            {
                return -1;
            }
            // The renderer binds the procedural set first and each model's textures after it, one
            // model's block after another in load order, so the slot is what precedes this block.
            // The base is recomputed here rather than read from model_tex_base_: this runs while
            // the scene is being applied, which is before create_descriptors() sets that.
            uint32_t base = static_cast<uint32_t>(scene_.texture_count());
            for (uint32_t m = 0; m < which; ++m)
            {
                base += static_cast<uint32_t>(models_[m].textures().size());
            }
            return static_cast<int32_t>(base + ref.index);
        }
        case TextureRef::Source::File:
            // A file-supplied texture would have to be decoded and inserted into the
            // descriptor array; the format can describe one but this build cannot supply
            // it, and returning -1 says so instead of sampling the wrong image.
            return -1;
    }
    return -1;
}

void Renderer::update_instance_bounds()
{
    const std::vector<SceneManager::RuntimeInstance>& instances = scene_manager_.instances();
    instance_bounds_.resize(instances.size());
    // A mesh id that this table does not have is a bug in whoever assigned it -- the streamed
    // path did exactly that once, and in a release build the read went past the end of the
    // vector into whatever followed it, which produced plausible-looking bounds for the wrong
    // mesh. It is reported (once per call) and the instance is left with a zero radius, which
    // the cull then drops, rather than silently reading memory.
    bool reported_bad_id = false;
    for (size_t i = 0; i < instances.size(); ++i)
    {
        const SceneManager::RuntimeInstance& instance = instances[i];
        if (instance.mesh_id >= meshes_.size())
        {
            if (!reported_bad_id)
            {
                reported_bad_id = true;
                spdlog::error("instance {} has mesh id {} but the mesh table has {} entries", i, instance.mesh_id,
                              meshes_.size());
            }
            instance_bounds_[i] = glm::vec4(0.0f);
            continue;
        }
        const MeshData& mesh = meshes_[instance.mesh_id];
        const glm::mat4& model = instance.transform;
        const float radius = instance.radius_scale * mesh.bounds.w;
        const glm::vec3 center = glm::vec3(model * glm::vec4(glm::vec3(mesh.bounds), 1.0f));
        instance_bounds_[i] = glm::vec4(center, radius);
    }
}

void Renderer::destroy()
{
    if (!app_)
        return; // already destroyed (idempotent for the destructor path)
    VK_CHECK(vkDeviceWaitIdle(ctx_.device()));
    destroy_im_gui();
    destroy_frames();
    destroy_passes();
    destroy_geometry();
    destroy_object_buffers();
    destroy_dynamic_buffers();
    destroy_cluster_buffers();
    destroy_descriptors();
    ibl_.destroy(ctx_);
    for (Model& model : models_)
    {
        model.destroy(ctx_);
    }
    models_.clear();
    model_paths_.clear();
    model_index_.clear();
    scene_.destroy(ctx_);
    pool_.destroy();
    destroy_present_semaphores();
    destroy_shadow_map();
    destroy_depth_copy();
    destroy_hiz_pyramids();
    destroy_hiz_decisions();
    destroy_capture_buffer();
    destroy_shadow_dump_buffer();
    destroy_depth_dump_buffer();
    destroy_hiz_dump_buffer();
    destroy_velocity_dump_buffer();
    destroy_color_dump_buffer();
    if (timestamp_pool_)
    {
        vkDestroyQueryPool(ctx_.device(), timestamp_pool_, nullptr);
        timestamp_pool_ = VK_NULL_HANDLE;
    }
    swap_.destroy(ctx_);
    app_ = nullptr;
}

// The cull pass has to test occlusion against a depth buffer, but it runs before the
// pass that produces one. It therefore reads a copy of the *previous* frame's resolved
// depth, and that copy cannot be a transient graph image: transient memory is reused
// within the frame, so a transient's contents never survive to the next one. Hence a
// persistent image, one per frame in flight: only frames sharing a slot touch that
// slot's copy, and those are already serialized by the slot's fence, so no extra
// synchronization is needed across frames.
void Renderer::create_depth_copy()
{
    VkDevice device = ctx_.device();
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        VkImageCreateInfo image_info = image_ci(VK_FORMAT_R32_SFLOAT, state_.extent,
                                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | // --dump-depth copies it out
                                                    VK_IMAGE_USAGE_SAMPLED_BIT,
                                                VK_SAMPLE_COUNT_1_BIT);
        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateImage(ctx_.allocator(), &image_info, &alloc_info, &depth_copy_images_[i],
                                &depth_copy_allocs_[i], nullptr));
        VkImageViewCreateInfo view_info =
            image_view_ci(depth_copy_images_[i], VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT);
        VK_CHECK(vkCreateImageView(device, &view_info, nullptr, &depth_copy_views_[i]));

        // Cleared to 1 (the far plane): the copy's contents are undefined until the
        // first depth copy run writes them, and zeros would read as "something is right
        // in front of the camera", i.e. as everything being occluded. Far means "nothing
        // occludes anything", the honest starting state for a measurement.
        ctx_.immediate_submit(
            [&](VkCommandBuffer cmd)
            {
                VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                barrier.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.image = depth_copy_images_[i];
                barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &barrier;
                vkCmdPipelineBarrier2(cmd, &dep);

                VkClearColorValue clear{};
                clear.float32[0] = 1.0f;
                vkCmdClearColorImage(cmd, depth_copy_images_[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
                                     &barrier.subresourceRange);

                // The cull pass declares COLOR_ATTACHMENT as the copy's first layout of
                // the frame, so that is where the clear leaves it.
                barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                VkDependencyInfo clear_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                clear_dep.imageMemoryBarrierCount = 1;
                clear_dep.pImageMemoryBarriers = &barrier;
                vkCmdPipelineBarrier2(cmd, &clear_dep);
            });
    }
    spdlog::info("Depth copy images created ({}x{} R32_SFLOAT, {} frames in flight)", state_.extent.width,
                 state_.extent.height, kMaxFramesInFlight);
}

void Renderer::destroy_depth_copy()
{
    VkDevice device = ctx_.device();
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        if (depth_copy_views_[i])
        {
            vkDestroyImageView(device, depth_copy_views_[i], nullptr);
            depth_copy_views_[i] = VK_NULL_HANDLE;
        }
        if (depth_copy_images_[i])
        {
            vkDestroyImage(device, depth_copy_images_[i], nullptr);
            vmaFreeMemory(ctx_.allocator(), depth_copy_allocs_[i]);
            depth_copy_images_[i] = VK_NULL_HANDLE;
            depth_copy_allocs_[i] = VK_NULL_HANDLE;
        }
    }
}

// One Hi-Z pyramid per frame in flight, in the same spirit as the depth copy: the cull
// pass of a later frame reads it, so it has to outlive the frame it was built in, and the
// frames that touch one slot's pyramid are exactly the ones the slot's fence serializes.
//
// Half resolution at level 0, halving to a single texel. A texel holds the farthest
// distance in the 2x2 block it covers, which is the value that makes "everything in this
// region is in front of that object" answerable with one fetch.
void Renderer::create_hiz_pyramids()
{
    VkDevice device = ctx_.device();
    hiz_levels_ = hiz_level_count(state_.extent.width, state_.extent.height);
    // The cascades' pyramids are sized from the shadow map, whose level 0 is half of one
    // layer. Only the cascades this run renders are built: a pyramid nothing can test
    // against is memory and a dispatch nobody reads.
    const uint32_t cascade_count = std::min(active_shadow_cascades_, kVkShadowCascades);
    hiz_cascade_levels_ = cascade_count > 0 ? hiz_level_count(config_.shadow_map_size, config_.shadow_map_size) : 0;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        const VkExtent2D level0{hiz_level_dimension(state_.extent.width, 0),
                                hiz_level_dimension(state_.extent.height, 0)};
        VkImageCreateInfo image_info =
            image_ci(VK_FORMAT_R32_SFLOAT, level0,
                     // TRANSFER_DST is the creation-time clear; TRANSFER_SRC is --dump-hiz, which copies
                     // the chain out. Without it the copy is a validation error rather than a copy the
                     // driver happens to perform -- and this dump's runs were never checked for
                     // validation errors until the motion-vector test started doing it for every dump.
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_SAMPLE_COUNT_1_BIT, hiz_levels_);
        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateImage(ctx_.allocator(), &image_info, &alloc_info, &hiz_images_[i], &hiz_allocs_[i], nullptr));

        // The whole chain, for sampling by explicit level.
        VkImageViewCreateInfo view_info = image_view_ci(hiz_images_[i], VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                                                        VK_IMAGE_VIEW_TYPE_2D, hiz_levels_, 1);
        VK_CHECK(vkCreateImageView(device, &view_info, nullptr, &hiz_views_[i]));

        // One view per level: imageStore names a level through the view it is bound as, so
        // there is one view per level rather than one per image.
        for (uint32_t level = 0; level < hiz_levels_; ++level)
        {
            VkImageViewCreateInfo level_view = image_view_ci(hiz_images_[i], VK_FORMAT_R32_SFLOAT,
                                                             VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D, 1, 1);
            level_view.subresourceRange.baseMipLevel = level;
            VK_CHECK(vkCreateImageView(device, &level_view, nullptr, &hiz_level_views_[i][level]));
        }

        const VkExtent2D cascade_level0{hiz_level_dimension(config_.shadow_map_size, 0),
                                        hiz_level_dimension(config_.shadow_map_size, 0)};
        for (uint32_t c = 0; c < cascade_count; ++c)
        {
            VkImageCreateInfo cascade_info =
                image_ci(VK_FORMAT_R32_SFLOAT, cascade_level0,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         VK_SAMPLE_COUNT_1_BIT, hiz_cascade_levels_);
            VK_CHECK(vmaCreateImage(ctx_.allocator(), &cascade_info, &alloc_info, &hiz_cascade_images_[i][c],
                                    &hiz_cascade_allocs_[i][c], nullptr));
            VkImageViewCreateInfo cascade_view =
                image_view_ci(hiz_cascade_images_[i][c], VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_IMAGE_VIEW_TYPE_2D, hiz_cascade_levels_, 1);
            VK_CHECK(vkCreateImageView(device, &cascade_view, nullptr, &hiz_cascade_views_[i][c]));
            for (uint32_t level = 0; level < hiz_cascade_levels_; ++level)
            {
                VkImageViewCreateInfo level_view =
                    image_view_ci(hiz_cascade_images_[i][c], VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                                  VK_IMAGE_VIEW_TYPE_2D, 1, 1);
                level_view.subresourceRange.baseMipLevel = level;
                VK_CHECK(vkCreateImageView(device, &level_view, nullptr, &hiz_cascade_level_views_[i][c][level]));
            }
        }
    }

    if (hiz_sampler_ == VK_NULL_HANDLE)
    {
        // maxLod must not clamp the chain: the tests fetch a specific level with
        // textureLod, and a maxLod of 1.0 (the value the single-mip samplers use) silently
        // serves level 1 for every coarse request -- a level whose texels mean something
        // else entirely at the uv the caller computed for, say, level 7.
        VkSamplerCreateInfo sampler_info =
            sampler_ci(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_LOD_CLAMP_NONE);
        sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        VK_CHECK(vkCreateSampler(device, &sampler_info, nullptr, &hiz_sampler_));
    }

    // Cleared to a distance far beyond anything the scene contains, then presented in the
    // layout every frame's first reader expects.
    //
    // The clear is not cosmetic. The pyramid is read by the cull pass *before* the frame
    // that fills it, so the first frames with each slot would otherwise test against
    // whatever the allocation happened to contain -- rejections made from noise, at the
    // start of every run, whose effect the temporal filter then carries forward. A pyramid
    // full of "very far" means "nothing occludes anything", which is the honest state for
    // a pyramid that has not been built yet. The cascades' pyramids are in the same
    // position: the first frames of a run would test the shadow map against uninitialized
    // memory, and a wrong cascade rejection is a shadow that goes missing.
    constexpr float kHiZEmptyDistance = 1.0e30f;
    ctx_.immediate_submit(
        [&](VkCommandBuffer cmd)
        {
            auto clear_chain = [&](VkImage image, uint32_t mips)
            {
                VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                barrier.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.image = image;
                barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &barrier;
                vkCmdPipelineBarrier2(cmd, &dep);

                VkClearColorValue clear{};
                clear.float32[0] = kHiZEmptyDistance;
                vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
                                     &barrier.subresourceRange);

                barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkDependencyInfo clear_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                clear_dep.imageMemoryBarrierCount = 1;
                clear_dep.pImageMemoryBarriers = &barrier;
                vkCmdPipelineBarrier2(cmd, &clear_dep);
            };
            for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
            {
                clear_chain(hiz_images_[i], hiz_levels_);
                for (uint32_t c = 0; c < cascade_count; ++c)
                {
                    clear_chain(hiz_cascade_images_[i][c], hiz_cascade_levels_);
                }
            }
        });
    spdlog::info(
        "Hi-Z pyramids created ({}x{} level 0, {} levels, {} frames in flight; {} cascade chains "
        "{}x{} level 0)",
        hiz_level_dimension(state_.extent.width, 0), hiz_level_dimension(state_.extent.height, 0), hiz_levels_,
        kMaxFramesInFlight, cascade_count, hiz_level_dimension(config_.shadow_map_size, 0), hiz_cascade_levels_);
}

void Renderer::destroy_hiz_pyramids()
{
    VkDevice device = ctx_.device();
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        for (VkImageView& level_view : hiz_level_views_[i])
        {
            if (level_view)
            {
                vkDestroyImageView(device, level_view, nullptr);
                level_view = VK_NULL_HANDLE;
            }
        }
        if (hiz_views_[i])
        {
            vkDestroyImageView(device, hiz_views_[i], nullptr);
            hiz_views_[i] = VK_NULL_HANDLE;
        }
        if (hiz_images_[i])
        {
            vkDestroyImage(device, hiz_images_[i], nullptr);
            vmaFreeMemory(ctx_.allocator(), hiz_allocs_[i]);
            hiz_images_[i] = VK_NULL_HANDLE;
            hiz_allocs_[i] = VK_NULL_HANDLE;
        }
        for (uint32_t c = 0; c < kVkShadowCascades; ++c)
        {
            for (VkImageView& level_view : hiz_cascade_level_views_[i][c])
            {
                if (level_view)
                {
                    vkDestroyImageView(device, level_view, nullptr);
                    level_view = VK_NULL_HANDLE;
                }
            }
            if (hiz_cascade_views_[i][c])
            {
                vkDestroyImageView(device, hiz_cascade_views_[i][c], nullptr);
                hiz_cascade_views_[i][c] = VK_NULL_HANDLE;
            }
            if (hiz_cascade_images_[i][c])
            {
                vkDestroyImage(device, hiz_cascade_images_[i][c], nullptr);
                vmaFreeMemory(ctx_.allocator(), hiz_cascade_allocs_[i][c]);
                hiz_cascade_images_[i][c] = VK_NULL_HANDLE;
                hiz_cascade_allocs_[i][c] = VK_NULL_HANDLE;
            }
        }
    }
    if (hiz_sampler_)
    {
        vkDestroySampler(device, hiz_sampler_, nullptr);
        hiz_sampler_ = VK_NULL_HANDLE;
    }
    hiz_levels_ = 0;
    hiz_cascade_levels_ = 0;
}

// One decision buffer per frame in flight, cleared to "no decision" at creation.
//
// The clear matters for the same reason the pyramids' does: the first frames have no
// previous frame to inherit decisions from, and a buffer full of garbage would be a set of
// rejections made about instances nobody tested. Zero bits mean "nothing is occluded", which
// is the honest state before anything has been decided.
void Renderer::create_hiz_decisions()
{
    hiz_decision_capacity_ = object_capacity_;
    const VkDeviceSize size = static_cast<VkDeviceSize>(object_capacity_) * sizeof(HizDecision);
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        // STORAGE_BUFFER for the pass that writes it and the cull pass that reads it,
        // TRANSFER_DST for the clear, and no host visibility: nothing reads it back.
        VkBufferCreateInfo buffer_ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_ci.size = size;
        buffer_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateBuffer(ctx_.allocator(), &buffer_ci, &alloc_info, &hiz_decision_buffers_[i],
                                 &hiz_decision_allocs_[i], nullptr));
    }
    ctx_.immediate_submit(
        [&](VkCommandBuffer cmd)
        {
            for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
            {
                vkCmdFillBuffer(cmd, hiz_decision_buffers_[i], 0, size, 0);
            }
        });
    spdlog::info("Hi-Z decision buffers created ({} instances, {} frames in flight, {:.1f} MB)", object_capacity_,
                 kMaxFramesInFlight, static_cast<double>(size) * kMaxFramesInFlight / (1024.0 * 1024.0));
}

void Renderer::destroy_hiz_decisions()
{
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        if (hiz_decision_buffers_[i])
        {
            vkDestroyBuffer(ctx_.device(), hiz_decision_buffers_[i], nullptr);
            vmaFreeMemory(ctx_.allocator(), hiz_decision_allocs_[i]);
            hiz_decision_buffers_[i] = VK_NULL_HANDLE;
            hiz_decision_allocs_[i] = VK_NULL_HANDLE;
        }
    }
    hiz_decision_capacity_ = 0;
}

void Renderer::create_shadow_map()
{
    VkDevice device = ctx_.device();
    // 2D array of shadow cascades: one depth shadow per directional cascade. The
    // array is allocated for the maximum, so raising the cascade count is a config
    // change rather than a new image.
    //
    // One map per frame in flight, like the depth copy and the Hi-Z pyramids. The shadow
    // pass of a frame writes its slot's map and that frame's scene pass samples it; the
    // next frame to use the slot overwrites it only after that slot's fence has retired
    // the earlier one. With a single shared map, frame N+1's shadow pass could overwrite
    // the cascades frame N was still sampling, and the two frames are not otherwise
    // ordered against each other.
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot)
    {
        VkImageCreateInfo image_info =
            image_ci(state_.depth_format, {config_.shadow_map_size, config_.shadow_map_size},
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT, // --dump-shadow-map copies it out
                     VK_SAMPLE_COUNT_1_BIT, 1, kMaxShadowCascades);
        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateImage(ctx_.allocator(), &image_info, &alloc_info, &shadow_images_[slot],
                                &shadow_allocs_[slot], nullptr));

        VkImageViewCreateInfo view_info =
            image_view_ci(shadow_images_[slot], state_.depth_format, VK_IMAGE_ASPECT_DEPTH_BIT,
                          VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, kMaxShadowCascades);
        VK_CHECK(vkCreateImageView(device, &view_info, nullptr, &shadow_views_[slot]));

        // One 2D view per cascade layer, used as the shadow render target.
        for (uint32_t c = 0; c < kMaxShadowCascades; ++c)
        {
            VkImageViewCreateInfo cv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            cv.image = shadow_images_[slot];
            cv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            cv.format = state_.depth_format;
            cv.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, c, 1};
            VK_CHECK(vkCreateImageView(device, &cv, nullptr, &shadow_cascade_views_[slot][c]));
        }
    }

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, 1.0f);
    sampler_info.compareEnable = VK_TRUE;
    sampler_info.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    sampler_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    VK_CHECK(vkCreateSampler(device, &sampler_info, nullptr, &state_.shadow_sampler));
    spdlog::info("Shadow map created ({}x{} {} cascades {} {}, 1 per frame in flight)", config_.shadow_map_size,
                 config_.shadow_map_size, active_shadow_cascades_, kMaxFramesInFlight,
                 static_cast<int>(state_.depth_format));
}

void Renderer::destroy_shadow_map()
{
    VkDevice device = ctx_.device();
    if (state_.shadow_sampler)
    {
        vkDestroySampler(device, state_.shadow_sampler, nullptr);
        state_.shadow_sampler = VK_NULL_HANDLE;
    }
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot)
    {
        if (shadow_views_[slot])
        {
            vkDestroyImageView(device, shadow_views_[slot], nullptr);
            shadow_views_[slot] = VK_NULL_HANDLE;
        }
        for (VkImageView& cv : shadow_cascade_views_[slot])
        {
            if (cv)
            {
                vkDestroyImageView(device, cv, nullptr);
                cv = VK_NULL_HANDLE;
            }
        }
        if (shadow_images_[slot])
        {
            vkDestroyImage(device, shadow_images_[slot], nullptr);
            vmaFreeMemory(ctx_.allocator(), shadow_allocs_[slot]);
            shadow_images_[slot] = VK_NULL_HANDLE;
        }
    }
}

bool Renderer::create_swapchain()
{
    VkExtent2D size = app_->framebuffer_size();
    if (!swap_.create(ctx_, size.width, size.height))
        return false;
    state_.extent = swap_.extent();
    state_.swap_format = swap_.format();
    state_.swap_is_srgb = Context::is_srgb_format(swap_.format());
    return true;
}

void Renderer::recreate_swapchain()
{
    VK_CHECK(vkDeviceWaitIdle(ctx_.device()));
    // If the surface has collapsed to zero size (e.g. during minimize), keep the
    // existing swapchain; creating one with a 0x0 extent would fail.
    VkExtent2D fb_size = app_->framebuffer_size();
    if (fb_size.width == 0 || fb_size.height == 0)
    {
        spdlog::info("Swapchain recreate deferred (surface size is zero)");
        return;
    }
    // Only what is sized from the extent is rebuilt. The passes keep their pipelines,
    // descriptor sets and descriptors: the TAA history is the one extent-sized resource any
    // of them owns, so a resize rebuilds that and nothing else. Recompiling thirteen passes'
    // shaders and recreating their pipelines to change a window size was the old path, and
    // on a drag-resize it happened once per frame.
    //
    // pool_.destroy() rather than pool_.reset(): reset() waits for the device, and this
    // path has already done that above.
    pool_.destroy(); // old-size transient attachments no longer needed
    taa_pass_.destroy_history(ctx_);
    destroy_depth_copy();
    destroy_hiz_pyramids(); // extent-sized, like the TAA history
    destroy_hiz_decisions();
    destroy_cluster_buffers(); // tile grid is sized from the old extent
    destroy_present_semaphores();
    swap_.destroy(ctx_);
    if (!create_swapchain())
    {
        // Nothing left to render into. The frame loop checks swap_.handle() and
        // blocks on window events instead of recording into a dead swapchain.
        spdlog::critical("Swapchain recreation failed; frame loop will idle until the next resize");
        return;
    }
    create_cluster_buffers();
    create_depth_copy();
    create_hiz_pyramids();
    create_hiz_decisions(); // sized from the object capacity, which a resize does not change
    taa_pass_.create_history(ctx_, state_); // after create_swapchain(): it reads state_.extent
    create_present_semaphores();
    spdlog::info("Swapchain recreated: {}x{}", swap_.extent().width, swap_.extent().height);
}

void Renderer::create_present_semaphores()
{
    present_semaphores_.resize(swap_.images().size());
    VkSemaphoreCreateInfo semaphore_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (VkSemaphore& semaphore : present_semaphores_)
    {
        VK_CHECK(vkCreateSemaphore(ctx_.device(), &semaphore_ci, nullptr, &semaphore));
    }
}

void Renderer::destroy_present_semaphores()
{
    for (VkSemaphore semaphore : present_semaphores_)
    {
        vkDestroySemaphore(ctx_.device(), semaphore, nullptr);
    }
    present_semaphores_.clear();
}

void Renderer::init_im_gui()
{
    VkDevice device = ctx_.device();

    // GPU timestamp queries: 2 queries per pass, per frame in flight.
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx_.physical_device(), &props);
    timestamp_period_ = props.limits.timestampPeriod;
    VkQueryPoolCreateInfo query_ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    query_ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_ci.queryCount = kMaxPasses * 2 * kMaxFramesInFlight;
    VK_CHECK(vkCreateQueryPool(device, &query_ci, nullptr, &timestamp_pool_));

    // ImGui descriptor pool (standard example sizes).
    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000},
    };
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool_ci.maxSets = 1000 * IM_ARRAYSIZE(pool_sizes);
    pool_ci.poolSizeCount = IM_ARRAYSIZE(pool_sizes);
    pool_ci.pPoolSizes = pool_sizes;
    VK_CHECK(vkCreateDescriptorPool(device, &pool_ci, nullptr, &imgui_pool_));

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui::GetIO().FontGlobalScale = 1.3f; // readable debug overlay
    ImGui_ImplGlfw_InitForVulkan(app_->window(), true);

    VkFormat swap_format = swap_.format();
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = ctx_.instance();
    info.PhysicalDevice = ctx_.physical_device();
    info.Device = device;
    info.QueueFamily = ctx_.queue_family();
    info.Queue = ctx_.graphics_queue();
    info.DescriptorPool = imgui_pool_;
    // ImGui reuses the swapchain images this frame acquired from, so the image
    // count must match the swapchain, not the frame-in-flight count.
    info.MinImageCount = static_cast<uint32_t>(swap_.images().size());
    info.ImageCount = static_cast<uint32_t>(swap_.images().size());
    info.PipelineInfoMain.RenderPass = VK_NULL_HANDLE;
    info.PipelineInfoMain.Subpass = 0;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &swap_format;
    info.UseDynamicRendering = true;
    ImGui_ImplVulkan_Init(&info);
    spdlog::info("ImGui initialized (dynamic rendering, {} passes timestamped)", kMaxPasses);
}

void Renderer::destroy_im_gui()
{
    if (!imgui_pool_)
        return;
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    vkDestroyDescriptorPool(ctx_.device(), imgui_pool_, nullptr);
    imgui_pool_ = VK_NULL_HANDLE;
}

void Renderer::begin_im_gui_frame()
{
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    const bool f1_down = glfwGetKey(app_->window(), GLFW_KEY_F1) == GLFW_PRESS;
    if (f1_down && !f1_down_)
        show_ui_ = !show_ui_;
    f1_down_ = f1_down;
    if (!show_ui_)
    {
        ImGui::Render();
        return;
    }

    ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360.0f, 280.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("vkengine");
    float fps = ImGui::GetIO().Framerate;
    ImGui::Text("FPS: %.1f  (%.3f ms/frame)", fps, 1000.0f / std::max(fps, 0.001f));
    float gpu_frame_ms = 0.0f;
    for (float pass_ms : pass_times_ms_) gpu_frame_ms += pass_ms;
    ImGui::Text("CPU submit: %.3f ms  GPU passes: %.3f ms", cpu_frame_ms_, gpu_frame_ms);
    ImGui::Separator();
    for (uint32_t i = 0; i < kMaxPasses; ++i)
    {
        ImGui::Text("%s pass: %.3f ms", kPassNames[i], pass_times_ms_[i]);
    }
    ImGui::Separator();
    ImGui::Text("Draw objects: %u", object_count());
    // Both numbers, because they are allowed to differ: the scene may declare more lights than
    // the renderer uploads, and that difference is exactly what used to be invisible.
    ImGui::Text("Point lights: %u (uploaded %u)", scene_manager_.light_count(), light_capacity_);
    ImGui::Text("Render path: %s, %ux MSAA", render_path_name(render_path_), resolved_samples_);
    if (config_.debug_view != DebugView::Final)
    {
        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.2f, 1.0f), "Debug view: %s", debug_view_name(config_.debug_view));
    }
    if (ImGui::CollapsingHeader("Image quality"))
    {
        ImGui::SliderFloat("Exposure", &state_.exposure, 0.1f, 2.0f, "%.2f");
        ImGui::SliderFloat("Bloom", &state_.bloom_intensity, 0.0f, 1.5f, "%.2f");
        ImGui::SliderFloat("AO strength", &state_.ao_strength, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Contrast", &state_.contrast, 0.5f, 1.5f, "%.2f");
        ImGui::SliderFloat("Saturation", &state_.saturation, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("Sharpen", &state_.sharpen, 0.0f, 1.0f, "%.2f");
    }
    const ResourcePoolStats pool_stats = pool_.stats();
    uint64_t hits = pool_stats.hits;
    uint64_t misses = pool_stats.misses;
    float hit_rate = (hits + misses) > 0 ? 100.0f * static_cast<float>(hits) / static_cast<float>(hits + misses) : 0.0f;
    ImGui::Text("Transient images: %zu (hit %.1f%%, dedicated %zu)", pool_stats.slots, hit_rate,
                pool_stats.dedicated_slots);
    const double logical_mb = static_cast<double>(pool_stats.logical_image_bytes) / (1024.0 * 1024.0);
    const double physical_mb = static_cast<double>(pool_stats.physical_bytes) / (1024.0 * 1024.0);
    ImGui::Text("Transient memory: %.1f MB logical / %.1f MB physical", logical_mb, physical_mb);

    VkPhysicalDeviceMemoryProperties memory_properties{};
    vkGetPhysicalDeviceMemoryProperties(ctx_.physical_device(), &memory_properties);
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(ctx_.allocator(), budgets.data());
    VkDeviceSize device_usage = 0;
    VkDeviceSize device_budget = 0;
    for (uint32_t heap = 0; heap < memory_properties.memoryHeapCount; ++heap)
    {
        if ((memory_properties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
        {
            device_usage += budgets[heap].usage;
            device_budget += budgets[heap].budget;
        }
    }
    ImGui::Text("Device memory: %.0f / %.0f MB", static_cast<double>(device_usage) / (1024.0 * 1024.0),
                static_cast<double>(device_budget) / (1024.0 * 1024.0));

    if (ImGui::CollapsingHeader("Render Graph"))
    {
        for (uint32_t pass : graph_.execution_order())
        {
            ImGui::BulletText("%u: %.*s (%zu successor%s)", pass, static_cast<int>(graph_.pass_name(pass).size()),
                              graph_.pass_name(pass).data(), graph_.successors(pass).size(),
                              graph_.successors(pass).size() == 1 ? "" : "s");
        }
        if (ImGui::Button("Export render_graph.dot"))
        {
            if (write_render_graph("render_graph.dot"))
                spdlog::info("Exported render_graph.dot");
            else
                spdlog::error("Failed to export render_graph.dot");
        }
    }
    ImGui::End();

    ImGui::Render();
}

void Renderer::readback_timestamps()
{
    if (!timestamp_pool_)
        return;
    // WAIT_BIT, not WITH_AVAILABILITY: the availability flag would add a second
    // uint64 per query and require a matching stride, and the result is already
    // guaranteed to be resolved because this parity's fence was waited on above
    // and every query in the range was written by an earlier frame.
    std::array<uint64_t, kMaxPasses * 2> timestamps{};
    VkResult result = vkGetQueryPoolResults(ctx_.device(), timestamp_pool_, frame_index_ * kMaxPasses * 2,
                                            kMaxPasses * 2, sizeof(timestamps), timestamps.data(), sizeof(uint64_t),
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (result != VK_SUCCESS)
        return;
    for (uint32_t i = 0; i < kMaxPasses; ++i)
    {
        const uint64_t start = timestamps[i * 2];
        const uint64_t end = timestamps[i * 2 + 1];
        pass_times_ms_[i] = (end > start) ? static_cast<float>((end - start) * timestamp_period_ / 1e6) : 0.0f;
    }
}

void Renderer::create_frames()
{
    VkDevice device = ctx_.device();
    for (Frame& frame : frames_)
    {
        VkCommandPoolCreateInfo pool_ci = cmd_pool_ci(ctx_.queue_family());
        VK_CHECK(vkCreateCommandPool(device, &pool_ci, nullptr, &frame.cmd_pool));

        VkCommandBufferAllocateInfo alloc_info = cmd_buffer_aci(frame.cmd_pool);
        VK_CHECK(vkAllocateCommandBuffers(device, &alloc_info, &frame.cmd));

        VkSemaphoreCreateInfo semaphore_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(device, &semaphore_ci, nullptr, &frame.image_available));

        VkFenceCreateInfo fence_ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fence_ci.flags = VK_FENCE_CREATE_SIGNALED_BIT; // first wait returns immediately
        VK_CHECK(vkCreateFence(device, &fence_ci, nullptr, &frame.in_flight));
    }

    // One timeline semaphore for the whole run, not one per slot: it orders submissions
    // against each other, which is what the shared TAA history pair needs. See the member
    // comment.
    VkSemaphoreTypeCreateInfo timeline_type_ci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    timeline_type_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    timeline_type_ci.initialValue = 0;
    VkSemaphoreCreateInfo timeline_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    timeline_ci.pNext = &timeline_type_ci;
    VK_CHECK(vkCreateSemaphore(device, &timeline_ci, nullptr, &frame_timeline_));
    frame_timeline_value_ = 0;

    spdlog::info("{} frames in flight created", kMaxFramesInFlight);
}

void Renderer::destroy_frames()
{
    VkDevice device = ctx_.device();
    for (Frame& frame : frames_)
    {
        if (frame.in_flight)
            vkDestroyFence(device, frame.in_flight, nullptr);
        if (frame.image_available)
            vkDestroySemaphore(device, frame.image_available, nullptr);
        if (frame.cmd_pool)
            vkDestroyCommandPool(device, frame.cmd_pool, nullptr);
    }
    if (frame_timeline_)
    {
        vkDestroySemaphore(device, frame_timeline_, nullptr);
        frame_timeline_ = VK_NULL_HANDLE;
    }
}

namespace
{

    // Halton radical-inverse sequence for the TAA subpixel jitter.
    float halton(uint32_t index, uint32_t base)
    {
        float result = 0.0f;
        float f = 1.0f / static_cast<float>(base);
        uint32_t i = index;
        while (i > 0)
        {
            result += f * static_cast<float>(i % base);
            i /= base;
            f /= static_cast<float>(base);
        }
        return result;
    }

    void create_host_buffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer,
                            VmaAllocation& allocation, void*& mapped)
    {
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = size;
        buffer_info.usage = usage;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
        alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        // These buffers are permanently mapped and rewritten every frame, and there
        // is no vmaFlushAllocation in the frame path. Ask for coherent host memory
        // so the writes are visible to the GPU without an explicit flush; VMA falls
        // back to non-coherent memory if the device has none, which the check below
        // reports instead of leaving a silent stale-data hazard.
        alloc_info.preferredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VK_CHECK(vmaCreateBuffer(ctx.allocator(), &buffer_info, &alloc_info, &buffer, &allocation, nullptr));
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(ctx.allocator(), allocation, &info);
        mapped = info.pMappedData;

        VkPhysicalDeviceMemoryProperties memory_properties{};
        vkGetPhysicalDeviceMemoryProperties(ctx.physical_device(), &memory_properties);
        const bool coherent = info.memoryType < memory_properties.memoryTypeCount &&
            (memory_properties.memoryTypes[info.memoryType].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        if (!coherent)
        {
            spdlog::warn(
                "Persistently mapped buffer landed in non-coherent host memory (type {}); writes need "
                "vmaFlushAllocation on this device",
                info.memoryType);
        }
    }

    VkBuffer create_device_buffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                                  VmaAllocation& outAllocation)
    {
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = size;
        buffer_info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ctx.configure_upload_destination(buffer_info);

        VmaAllocationCreateInfo device_alloc_info{};
        device_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VkBuffer buffer = VK_NULL_HANDLE;
        VK_CHECK(vmaCreateBuffer(ctx.allocator(), &buffer_info, &device_alloc_info, &buffer, &outAllocation, nullptr));

        VkBufferCreateInfo staging_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        staging_info.size = size;
        staging_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkBuffer staging = VK_NULL_HANDLE;
        VmaAllocation staging_alloc = VK_NULL_HANDLE;
        VmaAllocationCreateInfo staging_alloc_info{};
        staging_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
        staging_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        VK_CHECK(
            vmaCreateBuffer(ctx.allocator(), &staging_info, &staging_alloc_info, &staging, &staging_alloc, nullptr));

        void* mapped = nullptr;
        VK_CHECK(vmaMapMemory(ctx.allocator(), staging_alloc, &mapped));
        std::memcpy(mapped, data, size);
        vmaUnmapMemory(ctx.allocator(), staging_alloc);

        VmaAllocator allocator = ctx.allocator();
        ctx.submit_upload(
            [&](VkCommandBuffer cmd)
            {
                VkBufferCopy copy{0, 0, size};
                vkCmdCopyBuffer(cmd, staging, buffer, 1, &copy);
            },
            [allocator, staging, staging_alloc] { vmaDestroyBuffer(allocator, staging, staging_alloc); });
        return buffer;
    }

} // namespace

// Copies the image this frame presented into a host-visible staging buffer.
//
// The copy goes in the frame's own command buffer, because that is the only place the
// presented image is known to be finished with rendering and not yet handed to the
// presentation engine. The graph leaves it in PRESENT_SRC_KHR, so the transition out and
// back is this function's job: a frame that ends in any other layout is a validation error
// at present time.
void Renderer::capture_frame(VkCommandBuffer cmd, VkImage present_image)
{
    if (capture_path_.empty() || present_image == VK_NULL_HANDLE || state_.extent.width == 0)
    {
        return;
    }
    const VkDeviceSize required = static_cast<VkDeviceSize>(state_.extent.width) * state_.extent.height * 4u;
    if (capture_buffer_ == VK_NULL_HANDLE || capture_size_ < required)
    {
        // Extent-sized and created on first use: a run without --screenshot never pays
        // for it, and a resize reallocates once.
        destroy_capture_buffer();
        create_host_buffer(ctx_, required, VK_BUFFER_USAGE_TRANSFER_DST_BIT, capture_buffer_, capture_alloc_,
                           capture_mapped_);
        capture_size_ = required;
    }

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = present_image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0; // tightly packed rows
    region.bufferImageHeight = 0;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {state_.extent.width, state_.extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, present_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, capture_buffer_, 1, &region);

    // Back to the layout the presentation engine expects.
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkDependencyInfo restore{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    restore.imageMemoryBarrierCount = 1;
    restore.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &restore);
    capture_ready_ = true;
}

void Renderer::destroy_capture_buffer()
{
    if (capture_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), capture_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), capture_alloc_);
        capture_buffer_ = VK_NULL_HANDLE;
        capture_alloc_ = VK_NULL_HANDLE;
        capture_mapped_ = nullptr;
        capture_size_ = 0;
    }
}

bool Renderer::save_capture(std::string& error)
{
    if (capture_path_.empty())
    {
        error = "no screenshot was requested";
        return false;
    }
    if (!capture_ready_ || capture_mapped_ == nullptr)
    {
        error = "no frame was captured (the run may have rendered none)";
        return false;
    }
    // The pixels are in the staging buffer because the GPU put them there.
    VK_CHECK(vkDeviceWaitIdle(ctx_.device()));

    // The swapchain's format is BGRA on this platform (and on most), and PNG wants RGBA.
    // Both formats the engine presents are 8-bit four-component, so the conversion is a
    // channel swap; anything else is refused rather than written out wrong.
    const VkFormat format = state_.swap_format;
    const bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
    const bool rgba = format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R8G8B8A8_SRGB;
    if (!bgra && !rgba)
    {
        error = fmt::format("cannot write a screenshot from swapchain format {}", static_cast<int>(format));
        return false;
    }

    const size_t pixels = static_cast<size_t>(state_.extent.width) * state_.extent.height;
    std::vector<uint8_t> converted(pixels * 4u);
    const auto* source = static_cast<const uint8_t*>(capture_mapped_);
    if (bgra)
    {
        for (size_t i = 0; i < pixels; ++i)
        {
            converted[i * 4 + 0] = source[i * 4 + 2];
            converted[i * 4 + 1] = source[i * 4 + 1];
            converted[i * 4 + 2] = source[i * 4 + 0];
            converted[i * 4 + 3] = source[i * 4 + 3];
        }
    }
    else
    {
        std::memcpy(converted.data(), source, converted.size());
    }

    if (!write_png_rgba8(capture_path_, state_.extent.width, state_.extent.height, converted.data(),
                         static_cast<size_t>(state_.extent.width) * 4u, error))
    {
        return false;
    }
    spdlog::info("Screenshot written to '{}' ({}x{})", capture_path_, state_.extent.width, state_.extent.height);
    return true;
}

// Copies the live cascade layers of the shadow map into a host-visible staging buffer.
//
// Recorded after the graph has executed, so the map holds this frame's finished render.
// The graph leaves it in DEPTH_STENCIL_READ_ONLY (the scene and Hi-Z passes sample it), and
// that is restored at the end here: leaving it in TRANSFER_SRC would be legal, since the
// shadow pass enters it as UNDEFINED and clears every layer it draws, but "the shadow map
// ends the frame readable" is an invariant worth keeping true in every run.
void Renderer::dump_shadow_map(VkCommandBuffer cmd)
{
    const uint32_t layers = shadow_dump_layers_ > 0 ? shadow_dump_layers_ : active_shadow_cascades_;
    if (shadow_dump_path_.empty() || state_.shadow_image == VK_NULL_HANDLE || layers == 0)
    {
        return;
    }
    const VkDeviceSize layer_bytes =
        static_cast<VkDeviceSize>(config_.shadow_map_size) * config_.shadow_map_size * sizeof(float);
    const VkDeviceSize required = layer_bytes * layers;
    if (shadow_dump_buffer_ == VK_NULL_HANDLE || shadow_dump_size_ < required)
    {
        destroy_shadow_dump_buffer();
        create_host_buffer(ctx_, required, VK_BUFFER_USAGE_TRANSFER_DST_BIT, shadow_dump_buffer_, shadow_dump_alloc_,
                           shadow_dump_mapped_);
        shadow_dump_size_ = required;
    }

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = state_.shadow_image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);

    for (uint32_t layer = 0; layer < layers; ++layer)
    {
        VkBufferImageCopy region{};
        region.bufferOffset = layer_bytes * layer;
        region.bufferRowLength = 0; // tightly packed rows
        region.bufferImageHeight = 0;
        region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, layer, 1};
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {config_.shadow_map_size, config_.shadow_map_size, 1};
        vkCmdCopyImageToBuffer(cmd, state_.shadow_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, shadow_dump_buffer_, 1,
                               &region);
    }

    barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkDependencyInfo restore{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    restore.imageMemoryBarrierCount = 1;
    restore.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &restore);
    shadow_dump_ready_ = true;
}

void Renderer::destroy_shadow_dump_buffer()
{
    if (shadow_dump_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), shadow_dump_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), shadow_dump_alloc_);
        shadow_dump_buffer_ = VK_NULL_HANDLE;
        shadow_dump_alloc_ = VK_NULL_HANDLE;
        shadow_dump_mapped_ = nullptr;
        shadow_dump_size_ = 0;
    }
}

bool Renderer::save_shadow_map_dump(std::string& error)
{
    if (shadow_dump_path_.empty())
    {
        error = "no shadow map dump was requested";
        return false;
    }
    if (!shadow_dump_ready_ || shadow_dump_mapped_ == nullptr)
    {
        error = "no shadow map was dumped (the run may have rendered none)";
        return false;
    }
    VK_CHECK(vkDeviceWaitIdle(ctx_.device()));

    const uint32_t layers = shadow_dump_layers_ > 0 ? shadow_dump_layers_ : active_shadow_cascades_;
    const uint32_t side = config_.shadow_map_size;
    const size_t pixels = static_cast<size_t>(side) * side * layers;
    // The depths are floats, and the point of this file is to compare two runs exactly, so
    // all four bytes of each 32-bit pattern go out as they are, one per channel. The alpha
    // channel is data here, not opacity: dropping it would leave 24 bits of a float and
    // make "identical" mean "identical to within a factor of two".
    const auto* source = static_cast<const uint8_t*>(shadow_dump_mapped_);
    std::vector<uint8_t> packed(pixels * 4u);
    std::memcpy(packed.data(), source, packed.size());

    if (!write_png_rgba8(shadow_dump_path_, side, side * layers, packed.data(), static_cast<size_t>(side) * 4u, error))
    {
        return false;
    }
    spdlog::info("Shadow map written to '{}' ({}x{} per layer, {} layers, raw 32-bit depths in RGB)", shadow_dump_path_,
                 side, side, layers);
    return true;
}

// Copies this frame's depth copy -- the camera view's depth, one float per pixel -- into a
// host-visible staging buffer.
//
// Same shape as dump_shadow_map and for the same reason: the camera's occlusion decisions
// are made from this depth, and the only way to say "the decisions did not change what was
// drawn" without appealing to the counters is to render the frame twice, once with them and
// once without, and compare the depth texel by texel. The copy is the right source rather
// than the resolved scene depth: it already exists for the estimate, it is one colour-aspect
// float image rather than a depth image, and it is this slot's own, so no layout games are
// needed beyond what the depth copy pass already does.
void Renderer::dump_depth(VkCommandBuffer cmd)
{
    if (depth_dump_path_.empty() || state_.depth_copy_image == VK_NULL_HANDLE || state_.extent.width == 0)
    {
        return;
    }
    const VkDeviceSize required = static_cast<VkDeviceSize>(state_.extent.width) * state_.extent.height * sizeof(float);
    if (depth_dump_buffer_ == VK_NULL_HANDLE || depth_dump_size_ < required)
    {
        destroy_depth_dump_buffer();
        create_host_buffer(ctx_, required, VK_BUFFER_USAGE_TRANSFER_DST_BIT, depth_dump_buffer_, depth_dump_alloc_,
                           depth_dump_mapped_);
        depth_dump_size_ = required;
    }

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    // COLOR_ATTACHMENT_OPTIMAL, not SHADER_READ_ONLY: the depth copy pass writes this image
    // as a colour attachment and nothing reads it afterwards within the frame, so that is
    // where the graph leaves it, and that is the state the next frame's cull pass declares
    // it enters in.
    barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = state_.depth_copy_image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {state_.extent.width, state_.extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, state_.depth_copy_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depth_dump_buffer_, 1,
                           &region);

    // Back to the layout the next frame with this slot expects to find it in, which is the
    // one the cull pass declares as its entry: the depth copy is written as a colour
    // attachment, and a dump that left it in TRANSFER_SRC would make that declaration a lie.
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkDependencyInfo restore{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    restore.imageMemoryBarrierCount = 1;
    restore.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &restore);
    depth_dump_ready_ = true;
}

void Renderer::destroy_depth_dump_buffer()
{
    if (depth_dump_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), depth_dump_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), depth_dump_alloc_);
        depth_dump_buffer_ = VK_NULL_HANDLE;
        depth_dump_alloc_ = VK_NULL_HANDLE;
        depth_dump_mapped_ = nullptr;
        depth_dump_size_ = 0;
    }
}

// Copies this slot's camera pyramid out, level 0 first and each level's rows below it, with
// the shorter levels padded by whatever the buffer held. Purely a diagnostic: the pyramid is
// the input the occlusion decisions are made from, and the decisions of two frames can only
// differ if this differs.
void Renderer::dump_hiz(VkCommandBuffer cmd)
{
    if (hiz_dump_path_.empty() || state_.hiz_image == VK_NULL_HANDLE || state_.hiz_levels == 0)
    {
        return;
    }
    const uint32_t width = hiz_level_dimension(state_.extent.width, 0);
    uint32_t height = 0;
    for (uint32_t level = 0; level < state_.hiz_levels; ++level)
    {
        height += hiz_level_dimension(state_.extent.height, level);
    }
    const VkDeviceSize required = static_cast<VkDeviceSize>(width) * height * sizeof(float);
    if (hiz_dump_buffer_ == VK_NULL_HANDLE || hiz_dump_size_ < required)
    {
        destroy_hiz_dump_buffer();
        create_host_buffer(ctx_, required, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hiz_dump_buffer_, hiz_dump_alloc_,
                           hiz_dump_mapped_);
        hiz_dump_size_ = required;
    }

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = state_.hiz_image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, state_.hiz_levels, 0, 1};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkDeviceSize offset = 0;
    for (uint32_t level = 0; level < state_.hiz_levels; ++level)
    {
        const uint32_t level_width = hiz_level_dimension(state_.extent.width, level);
        const uint32_t level_height = hiz_level_dimension(state_.extent.height, level);
        VkBufferImageCopy region{};
        region.bufferOffset = offset;
        region.bufferRowLength = width; // one row of the widest level, so the rows line up
        region.bufferImageHeight = level_height;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {level_width, level_height, 1};
        vkCmdCopyImageToBuffer(cmd, state_.hiz_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, hiz_dump_buffer_, 1,
                               &region);
        offset += static_cast<VkDeviceSize>(width) * level_height * sizeof(float);
    }

    barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDependencyInfo restore{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    restore.imageMemoryBarrierCount = 1;
    restore.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &restore);
    hiz_dump_ready_ = true;
}

void Renderer::destroy_hiz_dump_buffer()
{
    if (hiz_dump_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), hiz_dump_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), hiz_dump_alloc_);
        hiz_dump_buffer_ = VK_NULL_HANDLE;
        hiz_dump_alloc_ = VK_NULL_HANDLE;
        hiz_dump_mapped_ = nullptr;
        hiz_dump_size_ = 0;
    }
}

bool Renderer::save_hiz_dump(std::string& error)
{
    if (hiz_dump_path_.empty())
    {
        error = "no pyramid dump was requested";
        return false;
    }
    if (!hiz_dump_ready_ || hiz_dump_mapped_ == nullptr)
    {
        error = "no pyramid was dumped (the run may have rendered none)";
        return false;
    }
    VK_CHECK(vkDeviceWaitIdle(ctx_.device()));

    const uint32_t width = hiz_level_dimension(state_.extent.width, 0);
    uint32_t height = 0;
    for (uint32_t level = 0; level < state_.hiz_levels; ++level)
    {
        height += hiz_level_dimension(state_.extent.height, level);
    }
    const size_t texels = static_cast<size_t>(width) * height;
    const auto* source = static_cast<const uint8_t*>(hiz_dump_mapped_);
    std::vector<uint8_t> packed(texels * 4u);
    std::memcpy(packed.data(), source, packed.size());
    if (!write_png_rgba8(hiz_dump_path_, width, height, packed.data(), static_cast<size_t>(width) * 4u, error))
    {
        return false;
    }
    spdlog::info("Hi-Z pyramid written to '{}' ({}x{}, {} levels stacked, raw 32-bit distances)", hiz_dump_path_, width,
                 height, state_.hiz_levels);
    return true;
}

bool Renderer::save_depth_dump(std::string& error)
{
    if (depth_dump_path_.empty())
    {
        error = "no depth dump was requested";
        return false;
    }
    if (!depth_dump_ready_ || depth_dump_mapped_ == nullptr)
    {
        error = "no depth was dumped (the run may have rendered none)";
        return false;
    }
    VK_CHECK(vkDeviceWaitIdle(ctx_.device()));

    const size_t pixels = static_cast<size_t>(state_.extent.width) * state_.extent.height;
    const auto* source = static_cast<const uint8_t*>(depth_dump_mapped_);
    std::vector<uint8_t> packed(pixels * 4u);
    std::memcpy(packed.data(), source, packed.size());

    if (!write_png_rgba8(depth_dump_path_, state_.extent.width, state_.extent.height, packed.data(),
                         static_cast<size_t>(state_.extent.width) * 4u, error))
    {
        return false;
    }
    spdlog::info("Depth written to '{}' ({}x{}, raw 32-bit depths in RGBA)", depth_dump_path_, state_.extent.width,
                 state_.extent.height);
    return true;
}

// The motion vectors' staging buffer, published into the frame state so the TAA pass can
// record the copy into it. Unlike the other dumps this is not a frame-end copy: the velocity
// target is a graph transient and TAA is its last reader, so the copy has to be recorded by
// that pass, while the image still holds this frame.
void Renderer::prepare_velocity_dump()
{
    if (velocity_dump_path_.empty() || state_.extent.width == 0)
    {
        state_.velocity_dump_buffer = VK_NULL_HANDLE;
        state_.velocity_dump_mapped = nullptr;
        return;
    }
    // Two 16-bit halves per texel, which is the same four bytes per texel the depth dump
    // moves -- the encoding carries over unchanged.
    const VkDeviceSize required = static_cast<VkDeviceSize>(state_.extent.width) * state_.extent.height * 4u;
    if (velocity_dump_buffer_ == VK_NULL_HANDLE || velocity_dump_size_ < required)
    {
        destroy_velocity_dump_buffer();
        create_host_buffer(ctx_, required, VK_BUFFER_USAGE_TRANSFER_DST_BIT, velocity_dump_buffer_,
                           velocity_dump_alloc_, velocity_dump_mapped_);
        velocity_dump_size_ = required;
    }
    state_.velocity_dump_buffer = velocity_dump_buffer_;
    state_.velocity_dump_mapped = velocity_dump_mapped_;
}

void Renderer::destroy_velocity_dump_buffer()
{
    if (velocity_dump_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), velocity_dump_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), velocity_dump_alloc_);
        velocity_dump_buffer_ = VK_NULL_HANDLE;
        velocity_dump_alloc_ = VK_NULL_HANDLE;
        velocity_dump_mapped_ = nullptr;
        velocity_dump_size_ = 0;
    }
}

bool Renderer::save_velocity_dump(std::string& error)
{
    if (velocity_dump_path_.empty())
    {
        error = "no motion-vector dump was requested";
        return false;
    }
    if (!velocity_dump_ready_ || velocity_dump_mapped_ == nullptr)
    {
        error = "no motion vectors were dumped (the run may have rendered none)";
        return false;
    }
    VK_CHECK(vkDeviceWaitIdle(ctx_.device()));

    const size_t pixels = static_cast<size_t>(state_.extent.width) * state_.extent.height;
    const auto* source = static_cast<const uint8_t*>(velocity_dump_mapped_);
    std::vector<uint8_t> packed(pixels * 4u);
    std::memcpy(packed.data(), source, packed.size());

    if (!write_png_rgba8(velocity_dump_path_, state_.extent.width, state_.extent.height, packed.data(),
                         static_cast<size_t>(state_.extent.width) * 4u, error))
    {
        return false;
    }
    spdlog::info("Motion vectors written to '{}' ({}x{}, raw 16-bit halves in RGBA)", velocity_dump_path_,
                 state_.extent.width, state_.extent.height);
    return true;
}

// The colour dump's staging buffer, published for the post pass the same way.
void Renderer::prepare_color_dump()
{
    if (color_dump_path_.empty() || state_.extent.width == 0)
    {
        state_.color_dump_buffer = VK_NULL_HANDLE;
        state_.color_dump_mapped = nullptr;
        return;
    }
    const VkDeviceSize required = static_cast<VkDeviceSize>(state_.extent.width) * state_.extent.height * 4u;
    if (color_dump_buffer_ == VK_NULL_HANDLE || color_dump_size_ < required)
    {
        destroy_color_dump_buffer();
        create_host_buffer(ctx_, required, VK_BUFFER_USAGE_TRANSFER_DST_BIT, color_dump_buffer_, color_dump_alloc_,
                           color_dump_mapped_);
        color_dump_size_ = required;
    }
    state_.color_dump_buffer = color_dump_buffer_;
    state_.color_dump_mapped = color_dump_mapped_;
}

void Renderer::destroy_color_dump_buffer()
{
    if (color_dump_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), color_dump_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), color_dump_alloc_);
        color_dump_buffer_ = VK_NULL_HANDLE;
        color_dump_alloc_ = VK_NULL_HANDLE;
        color_dump_mapped_ = nullptr;
        color_dump_size_ = 0;
    }
}

bool Renderer::save_color_dump(std::string& error)
{
    if (color_dump_path_.empty())
    {
        error = "no colour dump was requested";
        return false;
    }
    if (!color_dump_ready_ || color_dump_mapped_ == nullptr)
    {
        error = "no frame was dumped (the run may have rendered none)";
        return false;
    }
    VK_CHECK(vkDeviceWaitIdle(ctx_.device()));

    const size_t pixels = static_cast<size_t>(state_.extent.width) * state_.extent.height;
    const auto* source = static_cast<const uint8_t*>(color_dump_mapped_);
    std::vector<uint8_t> packed(pixels * 4u);
    // The swapchain's bytes, swapped to RGBA when its format is BGRA -- the same conversion
    // the screenshot path makes, and for the same reason: the file is then a picture of the
    // frame rather than a picture of the memory layout. Two runs write the same swapchain
    // format, so the comparison is unaffected either way.
    const VkFormat format = state_.swap_format;
    const bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
    for (size_t i = 0; i < pixels; ++i)
    {
        packed[i * 4 + 0] = bgra ? source[i * 4 + 2] : source[i * 4 + 0];
        packed[i * 4 + 1] = source[i * 4 + 1];
        packed[i * 4 + 2] = bgra ? source[i * 4 + 0] : source[i * 4 + 2];
        packed[i * 4 + 3] = source[i * 4 + 3];
    }

    if (!write_png_rgba8(color_dump_path_, state_.extent.width, state_.extent.height, packed.data(),
                         static_cast<size_t>(state_.extent.width) * 4u, error))
    {
        return false;
    }
    spdlog::info("Frame written to '{}' ({}x{}, the swapchain's 8-bit channels, before the overlay)", color_dump_path_,
                 state_.extent.width, state_.extent.height);
    return true;
}

void Renderer::create_dynamic_buffers()
{
    for (Frame& frame : frames_)
    {
        create_host_buffer(ctx_, sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, frame.ubo_buffer,
                           frame.ubo_alloc, frame.ubo_mapped);

        VkDescriptorBufferInfo buffer_info{frame.ubo_buffer, 0, sizeof(SceneUBO)};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = frame.ubo_set;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        write.pBufferInfo = &buffer_info;
        vkUpdateDescriptorSets(ctx_.device(), 1, &write, 0, nullptr);
    }
    spdlog::info("Dynamic UBO buffers created");
}

void Renderer::create_object_buffers()
{
    // Reserve headroom so a later mesh injection can grow the scene without
    // reallocating these buffers (a reallocation would invalidate the descriptor
    // set that points at them, which is what forced a full device wait).
    object_capacity_ = object_count() + kObjectCapacitySlack;
    for (Frame& frame : frames_)
    {
        // ObjectData[] SSBO (host-visible, filled per frame).
        create_host_buffer(ctx_, object_capacity_ * sizeof(ObjectData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           frame.object_buffer, frame.object_alloc, frame.object_mapped);
        // GPU-written indirect command + draw count buffers.
        VkBufferCreateInfo indirect_ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        indirect_ci.size = object_capacity_ * sizeof(VkDrawIndexedIndirectCommand);
        indirect_ci.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VmaAllocationCreateInfo indirect_alloc_info{};
        indirect_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateBuffer(ctx_.allocator(), &indirect_ci, &indirect_alloc_info, &frame.indirect_buffer,
                                 &frame.indirect_alloc, nullptr));
        VkBufferCreateInfo count_ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        count_ci.size = sizeof(uint32_t);
        count_ci.usage =
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VmaAllocationCreateInfo count_alloc_info{};
        count_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateBuffer(ctx_.allocator(), &count_ci, &count_alloc_info, &frame.draw_count_buffer,
                                 &frame.draw_count_alloc, nullptr));

        // Host-visible transparent draw command list (sorted back-to-front on CPU). STORAGE as
        // well as INDIRECT: the transparent cull pass reads it and empties the entries a
        // decision proved hidden, so it is a storage buffer that happens to be drawn from.
        create_host_buffer(ctx_, object_capacity_ * sizeof(VkDrawIndexedIndirectCommand) + sizeof(uint32_t),
                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           frame.transparent_indirect_buffer, frame.transparent_indirect_alloc,
                           frame.transparent_indirect_mapped);

        // Instance index -> storage slot, read by the cull pass. Host-visible and
        // rewritten only when the instance list changes (startup and streamed
        // arrivals), because the mapping is a property of the list, not of the frame.
        create_host_buffer(ctx_, object_capacity_ * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           frame.instance_slot_buffer, frame.instance_slot_alloc, frame.instance_slot_mapped);
        frame.instance_slot_capacity = object_capacity_;

        // Coarse culling state: chunk bounds (two vec4 per chunk, so `chunk_count * 2`
        // vec4 slots) and the slot -> chunk map. Sizes are generous rather than exact --
        // the chunk count is a property of the content and would otherwise force this
        // buffer to be recreated whenever the grid changed, which would in turn force
        // the descriptor set to be rewritten.
        create_host_buffer(ctx_, kMaxChunks * 2 * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           frame.chunk_buffer, frame.chunk_alloc, frame.chunk_mapped);
        frame.chunk_capacity = kMaxChunks;
        create_host_buffer(ctx_, object_capacity_ * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           frame.instance_chunk_buffer, frame.instance_chunk_alloc, frame.instance_chunk_mapped);
        frame.instance_chunk_capacity = object_capacity_;

        // Per-view cull data (planes, projection, viewport), rewritten every frame.
        create_host_buffer(ctx_, kCullViewCount * sizeof(CullViewData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           frame.cull_view_buffer, frame.cull_view_alloc, frame.cull_view_mapped);
        frame.cull_view_capacity = kCullViewCount;
        // Cull diagnostics: six counters per cull view. Reset by vkCmdFillBuffer before
        // each camera-view dispatch, so the buffer needs TRANSFER_DST as well: without it
        // the fill is a validation error, and the counters silently keep accumulating
        // across frames instead of being per-frame.
        create_host_buffer(ctx_, kCullViewCount * kCullStatCount * sizeof(uint32_t),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           frame.cull_stats_buffer, frame.cull_stats_alloc, frame.cull_stats_mapped);
        frame.cull_stats_capacity = kCullViewCount * kCullStatCount;

        // The occlusion decisions are per (instance, view) and per frame slot, not per
        // frame in flight like the rest of this block: the cull pass reads the buffer the
        // *previous* frame wrote, so the buffers rotate with the frames rather than with
        // the slots they belong to. They are created with the pyramids, and sized like the
        // object buffers because every instance gets a decision every frame.

        // One indirect/count pair per shadow cascade. These are GPU-written and
        // reset by vkCmdFillBuffer at the start of every cull dispatch, so their
        // initial contents never need to be defined on the CPU.
        for (uint32_t cascade = 0; cascade < active_shadow_cascades_; ++cascade)
        {
            VkBufferCreateInfo cascade_indirect_ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            cascade_indirect_ci.size = object_capacity_ * sizeof(VkDrawIndexedIndirectCommand);
            cascade_indirect_ci.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            VmaAllocationCreateInfo cascade_indirect_alloc_info{};
            cascade_indirect_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VK_CHECK(vmaCreateBuffer(ctx_.allocator(), &cascade_indirect_ci, &cascade_indirect_alloc_info,
                                     &frame.cascade_indirect_buffer[cascade], &frame.cascade_indirect_alloc[cascade],
                                     nullptr));

            VkBufferCreateInfo cascade_count_ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            cascade_count_ci.size = sizeof(uint32_t);
            cascade_count_ci.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VmaAllocationCreateInfo cascade_count_alloc_info{};
            cascade_count_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VK_CHECK(vmaCreateBuffer(ctx_.allocator(), &cascade_count_ci, &cascade_count_alloc_info,
                                     &frame.cascade_count_buffer[cascade], &frame.cascade_count_alloc[cascade],
                                     nullptr));
        }

        // Binding 0/1 are single buffers; bindings 2/3 are arrays indexed by the
        // cull view (0 = camera, 1..active_shadow_cascades_ = cascades).
        VkDescriptorBufferInfo objects_info{frame.object_buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo meshes_info{mesh_data_buffer_, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo indirect_infos[kCullViewCount]{};
        VkDescriptorBufferInfo count_infos[kCullViewCount]{};
        indirect_infos[kVkCameraCullView] = {frame.indirect_buffer, 0, VK_WHOLE_SIZE};
        count_infos[kVkCameraCullView] = {frame.draw_count_buffer, 0, VK_WHOLE_SIZE};
        for (uint32_t cascade = 0; cascade < active_shadow_cascades_; ++cascade)
        {
            const uint32_t view = 1 + cascade;
            indirect_infos[view] = {frame.cascade_indirect_buffer[cascade], 0, VK_WHOLE_SIZE};
            count_infos[view] = {frame.cascade_count_buffer[cascade], 0, VK_WHOLE_SIZE};
        }
        VkDescriptorBufferInfo slots_info{frame.instance_slot_buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo chunks_info{frame.chunk_buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo instance_chunk_info{frame.instance_chunk_buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo stats_info{frame.cull_stats_buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo views_info{frame.cull_view_buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[9] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &objects_info, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 1, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &meshes_info, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 2, 0, kCullViewCount,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, indirect_infos, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 3, 0, kCullViewCount,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, count_infos, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 4, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &slots_info, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 5, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &chunks_info, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 6, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &instance_chunk_info, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 7, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &stats_info, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.object_set, 8, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &views_info, nullptr},
        };
        vkUpdateDescriptorSets(ctx_.device(), 9, writes, 0, nullptr);
    }
    upload_instance_slots();
    upload_chunks();
    spdlog::info("Object/indirect buffers + set 2 created ({} objects, {} cull views)", object_count(), kCullViewCount);
}

void Renderer::upload_chunks()
{
    const std::vector<SceneManager::Chunk>& chunks = scene_manager_.chunks();
    const std::vector<uint32_t>& instance_chunk = scene_manager_.instance_chunk();
    if (chunks.empty())
    {
        return;
    }

    for (Frame& frame : frames_)
    {
        if (!frame.chunk_mapped)
        {
            continue;
        }
        // Two vec4 per chunk: min then max, matching `chunkBounds[chunk * 2]` in the
        // shader.
        auto* bounds = static_cast<glm::vec4*>(frame.chunk_mapped);
        const size_t count = std::min<size_t>(chunks.size(), frame.chunk_capacity);
        for (size_t i = 0; i < count; ++i)
        {
            bounds[i * 2 + 0] = glm::vec4(chunks[i].bounds_min, 0.0f);
            bounds[i * 2 + 1] = glm::vec4(chunks[i].bounds_max, 0.0f);
        }

        if (!frame.instance_chunk_mapped)
        {
            continue;
        }
        const size_t slots = std::min<size_t>(instance_chunk.size(), frame.instance_chunk_capacity);
        std::memcpy(frame.instance_chunk_mapped, instance_chunk.data(), slots * sizeof(uint32_t));
        // Slots past the live list keep whatever was there; the dispatch never reaches
        // them because object_count is the live count.
    }
}

void Renderer::upload_instance_slots()
{
    const std::vector<uint32_t>& slots = scene_manager_.instance_slots();
    for (Frame& frame : frames_)
    {
        if (!frame.instance_slot_mapped)
        {
            continue;
        }
        // Only the live entries matter: the cull pass dispatches one invocation per
        // instance, so entries past instance_count() are never read.
        const size_t count = std::min<size_t>(slots.size(), frame.instance_slot_capacity);
        std::memcpy(frame.instance_slot_mapped, slots.data(), count * sizeof(uint32_t));
    }
}

void Renderer::destroy_object_buffers()
{
    for (Frame& frame : frames_)
    {
        for (uint32_t cascade = 0; cascade < active_shadow_cascades_; ++cascade)
        {
            if (frame.cascade_count_buffer[cascade])
            {
                vkDestroyBuffer(ctx_.device(), frame.cascade_count_buffer[cascade], nullptr);
                vmaFreeMemory(ctx_.allocator(), frame.cascade_count_alloc[cascade]);
                frame.cascade_count_buffer[cascade] = VK_NULL_HANDLE;
            }
            if (frame.cascade_indirect_buffer[cascade])
            {
                vkDestroyBuffer(ctx_.device(), frame.cascade_indirect_buffer[cascade], nullptr);
                vmaFreeMemory(ctx_.allocator(), frame.cascade_indirect_alloc[cascade]);
                frame.cascade_indirect_buffer[cascade] = VK_NULL_HANDLE;
            }
        }
        if (frame.instance_slot_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.instance_slot_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.instance_slot_alloc);
            frame.instance_slot_buffer = VK_NULL_HANDLE;
            frame.instance_slot_mapped = nullptr;
            frame.instance_slot_capacity = 0;
        }
        if (frame.cull_view_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.cull_view_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.cull_view_alloc);
            frame.cull_view_buffer = VK_NULL_HANDLE;
            frame.cull_view_mapped = nullptr;
            frame.cull_view_capacity = 0;
        }
        if (frame.chunk_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.chunk_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.chunk_alloc);
            frame.chunk_buffer = VK_NULL_HANDLE;
            frame.chunk_mapped = nullptr;
            frame.chunk_capacity = 0;
        }
        if (frame.instance_chunk_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.instance_chunk_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.instance_chunk_alloc);
            frame.instance_chunk_buffer = VK_NULL_HANDLE;
            frame.instance_chunk_mapped = nullptr;
            frame.instance_chunk_capacity = 0;
        }
        if (frame.cull_stats_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.cull_stats_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.cull_stats_alloc);
            frame.cull_stats_buffer = VK_NULL_HANDLE;
            frame.cull_stats_mapped = nullptr;
            frame.cull_stats_capacity = 0;
        }
        if (frame.transparent_indirect_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.transparent_indirect_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.transparent_indirect_alloc);
            frame.transparent_indirect_buffer = VK_NULL_HANDLE;
        }
        if (frame.draw_count_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.draw_count_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.draw_count_alloc);
            frame.draw_count_buffer = VK_NULL_HANDLE;
        }
        if (frame.indirect_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.indirect_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.indirect_alloc);
            frame.indirect_buffer = VK_NULL_HANDLE;
        }
        if (frame.object_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.object_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.object_alloc);
            frame.object_buffer = VK_NULL_HANDLE;
        }
    }
}

void Renderer::destroy_dynamic_buffers()
{
    for (Frame& frame : frames_)
    {
        if (frame.ubo_buffer)
        {
            vkDestroyBuffer(ctx_.device(), frame.ubo_buffer, nullptr);
            vmaFreeMemory(ctx_.allocator(), frame.ubo_alloc);
            frame.ubo_buffer = VK_NULL_HANDLE;
        }
    }
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot)
    {
        if (lights_buffers_[slot])
        {
            vkDestroyBuffer(ctx_.device(), lights_buffers_[slot], nullptr);
            vmaFreeMemory(ctx_.allocator(), lights_allocs_[slot]);
            lights_buffers_[slot] = VK_NULL_HANDLE;
            lights_mapped_[slot] = nullptr;
        }
    }
}

bool Renderer::create_descriptors()
{
    VkDevice device = ctx_.device();

    // Formats, sample count, exposure and the other presentation values are set once,
    // in init(), from the configuration. They used to be set here as well, which
    // silently overrode --samples and --exposure because create_descriptors() runs
    // after init() has already applied the config.

    // The shared sampler for the per-frame images the passes bind through sets of their own --
    // the ambient occlusion factor and, on the deferred path, the G-Buffer targets. Linear with
    // clamping, and maxLod clamped to the single mip those images have: a sampler advertising
    // more would let a shader ask for a level that was never written.
    {
        VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
        VK_CHECK(vkCreateSampler(device, &sampler_info, nullptr, &state_.linear_sampler));
    }

    // Point-light SSBO must exist before the set-3 descriptors below are written. One
    // per frame in flight: fill_objects rewrites the lights every frame and the frames
    // still executing are reading the copy they were submitted with. Which slot's
    // buffer is current is published into RenderState per frame, in draw_frame().
    // Sized from the scene's own light count rather than from a constant. The shaders read the
    // length of the buffer they are handed, so the number of lights uploaded *is* the number
    // they iterate: the two used to be separate values -- the upload clamped to a constant while
    // the shaders looped to the scene's count from the UBO -- and a scene with more lights than
    // the constant had every invocation read past the end of what the CPU wrote.
    const uint32_t scene_lights = scene_manager_.light_count();
    if (scene_lights > kMaxPointLights)
    {
        spdlog::warn("Scene declares {} point lights; the buffer holds {} and the rest are dropped", scene_lights,
                     kMaxPointLights);
    }
    light_capacity_ = std::clamp(scene_lights, 1u, kMaxPointLights);
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot)
    {
        create_host_buffer(ctx_, light_capacity_ * sizeof(RuntimePointLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           lights_buffers_[slot], lights_allocs_[slot], lights_mapped_[slot]);
    }
    // Tiled-light cluster SSBOs (GPU-written): per-tile light list + grid header.
    // These are sized from the current extent in create_cluster_buffers() so the
    // tiled light grid survives any window size.

    // scene pass: per-frame camera/light UBO (set 1), also read by the cull compute
    VkDescriptorSetLayoutBinding ubo_binding = desc_set_layout_binding(
        0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutCreateInfo ubo_layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ubo_layout_ci.bindingCount = 1;
    ubo_layout_ci.pBindings = &ubo_binding;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &ubo_layout_ci, nullptr, &state_.scene_ubo_layout));

    VkDescriptorPoolSize ubo_pool_size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo ubo_pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ubo_pool_ci.maxSets = kMaxFramesInFlight;
    ubo_pool_ci.poolSizeCount = 1;
    ubo_pool_ci.pPoolSizes = &ubo_pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &ubo_pool_ci, nullptr, &scene_ubo_pool_));

    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = scene_ubo_pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &state_.scene_ubo_layout;
    for (Frame& frame : frames_)
    {
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc_info, &frame.ubo_set));
    }

    // Bindless scene set 0: texture array (PARTIALLY_BOUND), shadow map, IBL.
    VkDescriptorSetLayoutBinding texture_binding = desc_set_layout_binding(
        0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT, kBindlessTextureCount);
    VkDescriptorSetLayoutBinding shadow_binding =
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding irradiance_binding =
        desc_set_layout_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding prefilter_binding =
        desc_set_layout_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding brdf_binding =
        desc_set_layout_binding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding env_binding =
        desc_set_layout_binding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding bindings[6] = {texture_binding,   shadow_binding, irradiance_binding,
                                                prefilter_binding, brdf_binding,   env_binding};
    VkDescriptorBindingFlags binding_flags[6] = {VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0, 0, 0, 0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo flags_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flags_ci.bindingCount = 6;
    flags_ci.pBindingFlags = binding_flags;
    VkDescriptorSetLayoutCreateInfo scene_set_layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    scene_set_layout_ci.pNext = &flags_ci;
    scene_set_layout_ci.bindingCount = 6;
    scene_set_layout_ci.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &scene_set_layout_ci, nullptr, &state_.scene_set_layout));

    VkDescriptorPoolSize scene_pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         (kBindlessTextureCount + 5) * kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo scene_pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    scene_pool_ci.maxSets = kMaxFramesInFlight;
    scene_pool_ci.poolSizeCount = 1;
    scene_pool_ci.pPoolSizes = &scene_pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &scene_pool_ci, nullptr, &scene_set_pool_));

    // One set per frame in flight. Binding 1 is that slot's cascade shadow map, and the
    // shadow map is per-slot; everything else the set points at (the bindless textures,
    // the IBL views) is shared and identical across the three. Writing one set per slot
    // once, here, is what keeps the per-frame shadow map off a shared set that a
    // submitted frame might still be reading.
    VkDescriptorSetLayout scene_layouts[kMaxFramesInFlight] = {};
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot) scene_layouts[slot] = state_.scene_set_layout;
    alloc_info.descriptorPool = scene_set_pool_;
    alloc_info.descriptorSetCount = kMaxFramesInFlight;
    alloc_info.pSetLayouts = scene_layouts;
    VK_CHECK(vkAllocateDescriptorSets(device, &alloc_info, scene_sets_));

    std::vector<VkDescriptorImageInfo> texture_infos;
    uint32_t model_texture_total = 0;
    for (const Model& model : models_)
    {
        model_texture_total += static_cast<uint32_t>(model.textures().size());
    }
    texture_infos.reserve(scene_.texture_count() + model_texture_total);
    for (size_t i = 0; i < scene_.texture_count(); ++i)
    {
        texture_infos.push_back(
            {scene_.texture_sampler(i), scene_.texture_view(i), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
    }
    // Each model's block follows the procedural set, one model after another in load order --
    // the same order resolve_texture_slot walks when it turns a reference into a slot.
    model_tex_base_ = static_cast<uint32_t>(texture_infos.size());
    for (const Model& model : models_)
    {
        for (const Texture& tex : model.textures())
        {
            texture_infos.push_back({tex.sampler(), tex.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        }
    }
    // The binding has exactly kBindlessTextureCount descriptors and the shader's array is
    // that long, so a scene with more textures than the budget cannot be described: the
    // write below is out of bounds (vkUpdateDescriptorSets has no bound of its own) and the
    // extra slots are unaddressable anyway. Refuse the scene instead of corrupting the set.
    if (texture_infos.size() > kBindlessTextureCount)
    {
        spdlog::critical("Scene needs {} textures ({} procedural + {} model) but the bindless array holds {}",
                         texture_infos.size(), scene_.texture_count(), model_texture_total, kBindlessTextureCount);
        return false;
    }
    // dstSet is deliberately not set here: it is the one field that differs per frame slot,
    // and the write loop at the end of this block fills it in along with the shadow view.
    VkWriteDescriptorSet writes[6];
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = static_cast<uint32_t>(texture_infos.size());
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = texture_infos.data();
    // imageView is filled in per slot by the write loop below.
    VkDescriptorImageInfo shadow_info{state_.shadow_sampler, VK_NULL_HANDLE,
                                      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo irradiance_info{ibl_.irradiance_sampler(), ibl_.irradiance_view(),
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo prefilter_info{ibl_.prefilter_sampler(), ibl_.prefilter_view(),
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo brdf_info{ibl_.brdf_sampler(), ibl_.brdf_view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo env_info{ibl_.env_sampler(), ibl_.env_view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &shadow_info;
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &irradiance_info;
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[3].pImageInfo = &prefilter_info;
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[4].pImageInfo = &brdf_info;
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[5].dstBinding = 5;
    writes[5].descriptorCount = 1;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[5].pImageInfo = &env_info;
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot)
    {
        shadow_info.imageView = shadow_views_[slot];
        for (VkWriteDescriptorSet& write : writes) write.dstSet = scene_sets_[slot];
        vkUpdateDescriptorSets(device, 6, writes, 0, nullptr);
    }

    // Set 2: per-frame object/mesh SSBOs plus one indirect/count buffer per cull
    // view. cull.comp.glsl indexes the last two bindings by view, so they are
    // descriptor arrays rather than single buffers.
    VkDescriptorSetLayoutBinding object_binding = desc_set_layout_binding(
        0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutBinding mesh_binding = desc_set_layout_binding(
        1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutBinding indirect_binding =
        desc_set_layout_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT, kCullViewCount);
    VkDescriptorSetLayoutBinding count_binding =
        desc_set_layout_binding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT, kCullViewCount);
    // Binding 4: instance index -> storage slot. Read only by the cull pass, which has
    // to emit the storage slot as firstInstance now that the object array is ordered
    // static-first rather than by instance index.
    VkDescriptorSetLayoutBinding slot_binding =
        desc_set_layout_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
    // Bindings 5/6: the coarse culling level. Binding 5 holds the chunk bounds, two
    // vec4 per chunk (min, max); binding 6 maps a storage slot to its chunk.
    VkDescriptorSetLayoutBinding chunk_binding =
        desc_set_layout_binding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutBinding instance_chunk_binding =
        desc_set_layout_binding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
    // Binding 7: cull diagnostics, one counter array so the reject reasons can be
    // reported instead of guessed at.
    VkDescriptorSetLayoutBinding stats_binding =
        desc_set_layout_binding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
    // Binding 8: per-view cull data (the six planes, the projection, the viewport). These
    // are per *view*, so they do not fit in the push-constant block alongside everything
    // else; a storage buffer is also where per-view data belongs.
    VkDescriptorSetLayoutBinding view_binding =
        desc_set_layout_binding(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutBinding object_bindings[9] = {object_binding,         mesh_binding,  indirect_binding,
                                                       count_binding,          slot_binding,  chunk_binding,
                                                       instance_chunk_binding, stats_binding, view_binding};
    VkDescriptorSetLayoutCreateInfo object_layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    object_layout_ci.bindingCount = 9;
    object_layout_ci.pBindings = object_bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &object_layout_ci, nullptr, &state_.scene_object_layout));

    const uint32_t object_descriptors_per_set = 7 + 2 * kCullViewCount;
    VkDescriptorPoolSize object_pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                          kMaxFramesInFlight * object_descriptors_per_set};
    VkDescriptorPoolCreateInfo object_pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    object_pool_ci.maxSets = kMaxFramesInFlight;
    object_pool_ci.poolSizeCount = 1;
    object_pool_ci.pPoolSizes = &object_pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &object_pool_ci, nullptr, &scene_object_pool_));

    alloc_info.descriptorPool = scene_object_pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &state_.scene_object_layout;
    for (Frame& frame : frames_)
    {
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc_info, &frame.object_set));
    }

    // Set 3: point-light SSBO + tiled cluster buffers (read by the scene fragment
    // shader; the cluster compute pass builds bindings 1/2 from binding 0).
    VkDescriptorSetLayoutBinding light_bindings[3] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT),
        desc_set_layout_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT),
    };
    VkDescriptorSetLayoutCreateInfo light_layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    light_layout_ci.bindingCount = 3;
    light_layout_ci.pBindings = light_bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &light_layout_ci, nullptr, &state_.lights_layout));

    // One set per frame in flight, because each binds that slot's own lights, tile list
    // and tile grid. A set cannot be rewritten while a submitted command buffer may still
    // be reading it, so the per-slot resources and the per-slot sets go together.
    VkDescriptorPoolSize light_pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo light_pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    light_pool_ci.maxSets = kMaxFramesInFlight;
    light_pool_ci.poolSizeCount = 1;
    light_pool_ci.pPoolSizes = &light_pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &light_pool_ci, nullptr, &lights_pool_));

    VkDescriptorSetLayout layouts[kMaxFramesInFlight] = {};
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot) layouts[slot] = state_.lights_layout;
    VkDescriptorSetAllocateInfo light_alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    light_alloc_info.descriptorPool = lights_pool_;
    light_alloc_info.descriptorSetCount = kMaxFramesInFlight;
    light_alloc_info.pSetLayouts = layouts;
    VK_CHECK(vkAllocateDescriptorSets(device, &light_alloc_info, lights_sets_));

    // Binding 0 points at the slot's point-light SSBO; bindings 1/2 (tile list + grid)
    // are written by create_cluster_buffers() once the extent-sized buffers exist.
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot)
    {
        VkDescriptorBufferInfo lights_info{lights_buffers_[slot], 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet light_write = {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, lights_sets_[slot], 0,      0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &lights_info,       nullptr};
        vkUpdateDescriptorSets(device, 1, &light_write, 0, nullptr);
    }
    return true;
}

void Renderer::create_cluster_buffers()
{
    VkDevice device = ctx_.device();
    const uint32_t tiles_x = std::max(1u, (state_.extent.width + kClusterTileSize - 1) / kClusterTileSize);
    const uint32_t tiles_y = std::max(1u, (state_.extent.height + kClusterTileSize - 1) / kClusterTileSize);
    const uint32_t tiles = tiles_x * tiles_y;

    // One list + grid per frame in flight. The cluster pass rewrites them every frame and
    // the scene pass of that same frame reads them; a single shared pair let the next
    // frame's dispatch overwrite the tiles the previous frame was still sampling from.
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot)
    {
        VkBufferCreateInfo list_ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        list_ci.size = static_cast<VkDeviceSize>(tiles) * kMaxLightsPerTile * sizeof(uint32_t);
        list_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VmaAllocationCreateInfo list_alloc_info{};
        list_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateBuffer(ctx_.allocator(), &list_ci, &list_alloc_info, &tile_list_buffers_[slot],
                                 &tile_list_allocs_[slot], nullptr));

        // Three words per tile: the light count that intersects it, where its list starts, and
        // whether the list was long enough. The third is what lets a tile that overflowed fall
        // back to testing every light instead of silently losing the ones that did not fit.
        VkBufferCreateInfo grid_ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        grid_ci.size = static_cast<VkDeviceSize>(tiles) * 3 * sizeof(uint32_t);
        grid_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VmaAllocationCreateInfo grid_alloc_info{};
        grid_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateBuffer(ctx_.allocator(), &grid_ci, &grid_alloc_info, &tile_grid_buffers_[slot],
                                 &tile_grid_allocs_[slot], nullptr));

        // Point this slot's set 3 bindings 1/2 at the fresh buffers. Each set belongs to
        // one frame in flight, so rewriting it never touches a set a submitted frame uses.
        VkDescriptorBufferInfo tiles_info{tile_list_buffers_[slot], 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo grid_info{tile_grid_buffers_[slot], 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, lights_sets_[slot], 1, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &tiles_info, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, lights_sets_[slot], 2, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &grid_info, nullptr},
        };
        vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
    }
    spdlog::info("Tiled cluster buffers created ({}x{} tiles, {} frames in flight)", tiles_x, tiles_y,
                 kMaxFramesInFlight);
}

void Renderer::destroy_cluster_buffers()
{
    VkDevice device = ctx_.device();
    for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot)
    {
        if (tile_grid_buffers_[slot])
        {
            vkDestroyBuffer(device, tile_grid_buffers_[slot], nullptr);
            vmaFreeMemory(ctx_.allocator(), tile_grid_allocs_[slot]);
            tile_grid_buffers_[slot] = VK_NULL_HANDLE;
        }
        if (tile_list_buffers_[slot])
        {
            vkDestroyBuffer(device, tile_list_buffers_[slot], nullptr);
            vmaFreeMemory(ctx_.allocator(), tile_list_allocs_[slot]);
            tile_list_buffers_[slot] = VK_NULL_HANDLE;
        }
    }
}

void Renderer::destroy_descriptors()
{
    VkDevice device = ctx_.device();
    if (state_.linear_sampler)
    {
        vkDestroySampler(device, state_.linear_sampler, nullptr);
        state_.linear_sampler = VK_NULL_HANDLE;
    }
    if (lights_pool_)
    {
        vkDestroyDescriptorPool(device, lights_pool_, nullptr);
        lights_pool_ = VK_NULL_HANDLE;
    }
    if (state_.lights_layout)
    {
        vkDestroyDescriptorSetLayout(device, state_.lights_layout, nullptr);
        state_.lights_layout = VK_NULL_HANDLE;
    }
    if (scene_object_pool_)
    {
        vkDestroyDescriptorPool(device, scene_object_pool_, nullptr);
        scene_object_pool_ = VK_NULL_HANDLE;
    }
    if (state_.scene_object_layout)
    {
        vkDestroyDescriptorSetLayout(device, state_.scene_object_layout, nullptr);
        state_.scene_object_layout = VK_NULL_HANDLE;
    }
    if (scene_set_pool_)
    {
        vkDestroyDescriptorPool(device, scene_set_pool_, nullptr);
        scene_set_pool_ = VK_NULL_HANDLE;
    }
    if (state_.scene_set_layout)
    {
        vkDestroyDescriptorSetLayout(device, state_.scene_set_layout, nullptr);
        state_.scene_set_layout = VK_NULL_HANDLE;
    }
    if (scene_ubo_pool_)
    {
        vkDestroyDescriptorPool(device, scene_ubo_pool_, nullptr);
        scene_ubo_pool_ = VK_NULL_HANDLE;
    }
    if (state_.scene_ubo_layout)
    {
        vkDestroyDescriptorSetLayout(device, state_.scene_ubo_layout, nullptr);
        state_.scene_ubo_layout = VK_NULL_HANDLE;
    }
}

void Renderer::check_shader_hot_reload()
{
    bool changed = false;
    for (const char* name : kShaderFiles)
    {
        std::error_code ec;
        auto mtime = std::filesystem::last_write_time(shader_directory() / name, ec);
        if (ec)
            continue;
        auto& last = shader_mtimes_[name];
        if (last != mtime)
        {
            last = mtime;
            changed = true;
        }
    }
    if (changed)
    {
        spdlog::info("Shader change detected, rebuilding pipelines");
        VK_CHECK(vkDeviceWaitIdle(ctx_.device()));
        destroy_passes();
        create_passes();
        spdlog::info("Pipelines rebuilt");
    }
}

void Renderer::create_passes()
{
    // Record current shader mtimes so the first hot-reload check is a no-op.
    for (const char* name : kShaderFiles)
    {
        std::error_code ec;
        auto mtime = std::filesystem::last_write_time(shader_directory() / name, ec);
        if (!ec)
            shader_mtimes_[name] = mtime;
    }
    // Every pass is created; the ones that belong to the other render path return immediately
    // from create(), declare() and record(). Skipping their creation entirely would leave
    // destroy() with nothing to destroy but a flag to check, and the flag is the same one the
    // graph already uses.
    state_.render_path = render_path_;
    cull_pass_.create(ctx_, state_);
    transparent_cull_pass_.create(ctx_, state_);
    cluster_pass_.create(ctx_, state_);
    shadow_pass_.create(ctx_, state_);
    sky_pass_.create(ctx_, state_);
    gbuffer_pass_.create(ctx_, state_);
    forward_depth_pass_.create(ctx_, state_);
    forward_color_pass_.create(ctx_, state_);
    deferred_lighting_pass_.create(ctx_, state_);
    transparent_pass_.create(ctx_, state_);
    depth_copy_pass_.create(ctx_, state_);
    hiz_build_pass_.create(ctx_, state_);
    hiz_decide_pass_.create(ctx_, state_);
    ssao_pass_.create(ctx_, state_);
    taa_pass_.create(ctx_, state_);
    bloom_pass_.create(ctx_, state_);
    post_pass_.create(ctx_, state_);
    ui_pass_.create(ctx_, state_);
}

void Renderer::destroy_passes()
{
    ui_pass_.destroy(ctx_);
    post_pass_.destroy(ctx_);
    bloom_pass_.destroy(ctx_);
    taa_pass_.destroy(ctx_);
    ssao_pass_.destroy(ctx_);
    depth_copy_pass_.destroy(ctx_);
    hiz_build_pass_.destroy(ctx_);
    hiz_decide_pass_.destroy(ctx_);
    transparent_pass_.destroy(ctx_);
    deferred_lighting_pass_.destroy(ctx_);
    forward_color_pass_.destroy(ctx_);
    gbuffer_pass_.destroy(ctx_);
    forward_depth_pass_.destroy(ctx_);
    sky_pass_.destroy(ctx_);
    shadow_pass_.destroy(ctx_);
    cluster_pass_.destroy(ctx_);
    cull_pass_.destroy(ctx_);
    transparent_cull_pass_.destroy(ctx_);
}

void Renderer::extract_frustum_planes(const glm::mat4& view_proj, glm::vec4 out_planes[6])
{
    // glm is column-major, so m[col][row]. Gribb/Hartmann: a plane through the
    // matrix rows, with inward normals and the inside half-space at >= 0, which is
    // exactly the test cull.comp.glsl performs. Row order here must stay in sync
    // with the six plane slots the shader expects.
    const glm::vec4 row0 = glm::vec4(view_proj[0][0], view_proj[1][0], view_proj[2][0], view_proj[3][0]);
    const glm::vec4 row1 = glm::vec4(view_proj[0][1], view_proj[1][1], view_proj[2][1], view_proj[3][1]);
    const glm::vec4 row2 = glm::vec4(view_proj[0][2], view_proj[1][2], view_proj[2][2], view_proj[3][2]);
    const glm::vec4 row3 = glm::vec4(view_proj[0][3], view_proj[1][3], view_proj[2][3], view_proj[3][3]);
    out_planes[0] = row3 + row0; // left:   clip.x + clip.w >= 0
    out_planes[1] = row3 - row0; // right:  clip.w - clip.x >= 0
    out_planes[2] = row3 + row1; // bottom: clip.y + clip.w >= 0
    out_planes[3] = row3 - row1; // top:    clip.w - clip.y >= 0
    out_planes[4] = row2; // near (reverse-Z): clip.z >= 0
    out_planes[5] = row3 - row2; // far:    clip.w - clip.z >= 0
}

void Renderer::update_camera(const App::Input& input)
{
    if (input.left_button)
    {
        camera_.orbit(static_cast<float>(input.cursor_delta.x) * 0.01f,
                      static_cast<float>(input.cursor_delta.y) * 0.01f);
    }
    if (input.scroll != 0.0)
    {
        camera_.dolly(static_cast<float>(input.scroll));
    }
    // Diagnostic motion source: VKENGINE_DIAG_ORBIT=<radians per frame> orbits the
    // camera continuously, so artifacts that only appear while the view moves
    // (temporal effects, per-frame culling, reprojection) can be reproduced and
    // screenshotted without a mouse.
    if (const char* orbit_step = env_value("VKENGINE_DIAG_ORBIT"))
    {
        camera_.orbit(static_cast<float>(std::atof(orbit_step)), 0.0f);
    }
}

void Renderer::fill_objects(Frame& frame, float time)
{
    // Advance the driven instances first: the scene manager owns the motion, and this
    // is the one place per frame where time enters it.
    //
    // VKENGINE_FREEZE_MOTION skips it. The occlusion tests compare against the previous
    // frame, so "the instance did not move and the camera did not move" is the only case
    // where a disagreement between the two frames is unambiguously a defect; freezing the
    // scene is how that case is produced without a second scene file.
    static const bool freeze_motion = env_enabled("VKENGINE_FREEZE_MOTION");
    if (!freeze_motion)
    {
        scene_manager_.update(time);
    }
    update_instance_bounds();
    const std::vector<SceneManager::RuntimeInstance>& instances = scene_manager_.instances();

    ObjectData* out = static_cast<ObjectData*>(frame.object_mapped);
    // Point lights are static; copy them into this frame slot's host-visible SSBO each
    // frame. The slot's own buffer, not a shared one: the frames still executing were
    // submitted with a pointer to theirs, and overwriting that from the CPU is a data
    // race the frame fence of *this* slot does not cover.
    const std::vector<RuntimePointLight>& lights = scene_manager_.lights();
    const uint32_t light_count = std::min(static_cast<uint32_t>(lights.size()), light_capacity_);
    for (uint32_t i = 0; i < light_capacity_; ++i)
    {
        RuntimePointLight& dst = static_cast<RuntimePointLight*>(lights_mapped_[frame_index_])[i];
        if (i < light_count)
        {
            dst = lights[i];
        }
        else
        {
            dst.pos = glm::vec4(0.0f, -1000.0f, 0.0f, 1.0f); // far away, zero contribution
            dst.color = glm::vec4(0.0f);
        }
    }

    if (prev_models_.size() != instances.size())
    {
        // A new instance has no previous transform, so seed the table with its *current* one.
        //
        // The identity matrix is the obvious-looking wrong answer, and it is wrong in a way
        // that hides for a long time: it says the instance stood at the world origin last
        // frame, which for anything in this scene is a displacement of metres. Two consumers
        // read prev_model as a real previous position -- the motion vectors, and the occlusion
        // certificate's motion margin -- and both then behave as if every instance were
        // teleporting.
        //
        // The reason it persisted is the static/dynamic split: a frame slot's object buffer
        // uploads its static prefix exactly once, so the slot that filled its buffer on the
        // very first frame kept these identity matrices for the whole run while the other two
        // slots, filled a frame later, carried real ones. That made the three slots disagree
        // about the same scene: the occlusion decisions on one slot out of three were made
        // with a sphere inflated by the distance from the origin (which is why that slot
        // dropped 2964 instances where the others dropped 11540), and its motion vectors
        // described a motion nobody performed. See docs/scene_architecture.md stage 8.
        prev_models_.resize(instances.size());
        for (size_t i = 0; i < instances.size(); ++i)
        {
            prev_models_[i] = instances[i].transform;
        }
    }

    // The instance array is in storage order: a static prefix that never changes,
    // followed by the dynamic instances. Only the dynamic tail is rewritten each
    // frame; the prefix is uploaded once per buffer, when that buffer is created (a
    // frame in flight may lag the first frame by up to kMaxFramesInFlight, so the
    // upload is keyed on the buffer rather than on the frame number).
    const size_t static_prefix = std::min<size_t>(scene_manager_.static_count(), instances.size());
    const size_t first = frame.object_static_prefix_uploaded ? static_prefix : 0;
    for (size_t i = first; i < instances.size(); ++i)
    {
        const SceneManager::RuntimeInstance& instance = instances[i];
        const glm::mat4& model = instance.transform;
        out[i] = {model,           prev_models_[i],          instance.color,
                  instance.params, instance.material_params, instance_bounds_[i],
                  instance.mesh_id};
        prev_models_[i] = model;
    }
    if (!frame.object_static_prefix_uploaded)
    {
        frame.object_static_prefix_uploaded = true;
    }
    // Bytes actually written, which is what the static/dynamic split is for: the
    // per-object record is 208 bytes, so a full rewrite at 50000 objects is ~10.4 MB
    // per frame and the dynamic subset should be ~20% of that.
    upload_bytes_ += (instances.size() - first) * sizeof(ObjectData);

    // Build a back-to-front sorted draw list for transparent objects.
    //
    // The test is the material's *resolved* alpha mode rather than base_color.a, which is
    // what it used to be. Sorting on the colour channel meant has_alpha was never read at
    // all, so a material that asked to blend with an opaque colour was drawn in the opaque
    // pass, and one that only *looked* transparent was blended even if it said otherwise.
    // The mode is also what selects the pipeline, so the list and the pipeline agree by
    // construction instead of by two similar-looking conditions.
    const glm::vec3 eye = camera_.eye();
    std::vector<std::pair<float, uint32_t>> transparent;
    for (size_t i = 0; i < instances.size(); ++i)
    {
        if (instances[i].alpha_mode == AlphaMode::Blend)
        {
            const glm::vec3 d = instances[i].position - eye;
            transparent.emplace_back(glm::dot(d, d), static_cast<uint32_t>(i));
        }
    }
    // Farthest first (largest distance first) -> back-to-front.
    std::sort(transparent.begin(), transparent.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    VkDrawIndexedIndirectCommand* cmds = static_cast<VkDrawIndexedIndirectCommand*>(frame.transparent_indirect_mapped);
    uint32_t t = 0;
    for (const auto& [dist, object_index] : transparent)
    {
        const SceneManager::RuntimeInstance& instance = instances[object_index];
        const uint32_t mesh_id = instance.mesh_id;
        const glm::vec3 delta = instance.position - eye;
        const float angular_radius =
            meshes_[mesh_id].bounds.w * instance.radius_scale / std::max(glm::length(delta), 0.001f);
        const uint32_t lod = meshes_[mesh_id].counts.w;
        const MeshData& mesh = meshes_[lod != UINT32_MAX && angular_radius < 0.045f ? lod : mesh_id];
        // firstInstance is the storage slot, and this loop already walks the instance list
        // in that order: `instances` is the storage-ordered array, so `object_index` is the
        // slot. Looking it up in the instance -> slot table was wrong twice over -- the
        // table is keyed by content index -- and drew a transparent instance with whatever
        // transform lived in the slot it happened to name.
        cmds[t++] = {mesh.counts.x, 1, mesh.counts.y, static_cast<int32_t>(mesh.counts.z), object_index};
    }
    frame.transparent_count = static_cast<uint32_t>(transparent.size());
    // The draw count lives as a uint32 right after the command array.
    uint32_t* count = reinterpret_cast<uint32_t*>(static_cast<char*>(frame.transparent_indirect_mapped) +
                                                  object_capacity_ * sizeof(VkDrawIndexedIndirectCommand));
    *count = frame.transparent_count;

    // VKENGINE_NO_TRANSPARENT empties the list, so the transparent pass draws nothing. The
    // image is deliberately wrong; the timing is the measurement, and it is the ceiling on
    // what culling this list could ever buy (the list is built and sorted on the CPU either
    // way, so this measures the draw, not the sort).
    static const bool no_transparent = env_enabled("VKENGINE_NO_TRANSPARENT");
    if (no_transparent)
    {
        frame.transparent_count = 0;
        *count = 0;
    }
}

uint32_t Renderer::stream_async_meshes()
{
    std::vector<std::pair<uint32_t, AsyncMesh>> completed;
    if (asset_loader_.poll_ready(completed) == 0)
        return 0;

    for (auto& [id, mesh] : completed)
    {
        const uint64_t vert_count = mesh.vertices.size();
        const uint64_t index_count = mesh.indices.size();
        const uint32_t streamed_index = scene_.add_mesh(mesh.vertices, mesh.indices);
        // Streamed meshes are numbered after everything the scene's own mesh list produced,
        // including the reduced-detail records the model section appends.
        const uint32_t mesh_id = kModelMeshBaseId + model_record_count_ + streamed_index;

        // The streamed mesh becomes a scene mesh, declared as a model primitive
        // because that is what it is: geometry loaded from a file at runtime. Its
        // bounds are the ones the backend measured while appending it.
        MeshDesc mesh_desc{};
        mesh_desc.source = MeshDesc::Source::Model;
        mesh_desc.model_mesh = mesh_id - kModelMeshBaseId;
        mesh_desc.bounds_radius = scene_.streamed_meshes()[streamed_index].bounds.w;

        MaterialDesc material{};
        material.base_color = glm::vec4(0.42f, 0.82f, 0.92f, 1.0f);
        material.metallic = 0.78f;
        material.roughness = 0.18f;
        material.base_color_texture = procedural_ref(ProceduralTexture::Checker);

        // Place streamed geometry in the outer crown: visibly asynchronous, but
        // subordinate to the central hero and material studies.
        constexpr int k_streamed = 4;
        for (int i = 0; i < k_streamed; ++i)
        {
            const float a = 2.0f * 3.14159265f * static_cast<float>(i) / static_cast<float>(k_streamed) + 0.3f;
            InstanceDesc instance{};
            instance.position = glm::vec3(std::cos(a) * 5.1f, 4.7f + 0.35f * std::sin(a * 2.0f), std::sin(a) * 5.1f);
            instance.scale = glm::vec3(0.44f);
            // Driven, so dynamic: the manager adds the orbit driver for it.
            instance.is_static = false;
            scene_manager_.add_streamed_instance(mesh_id, mesh_desc, material, instance,
                                                 [this](const TextureRef& ref) { return resolve_texture_slot(ref); });
        }
        spdlog::info("Streamed async mesh {} ({} verts, {} indices)", id, vert_count, index_count);
    }
    // The instance list grew, so the slot mapping the cull pass reads has to catch up
    // before the next frame dispatches over the new instances, and the spatial grid with
    // it. The caller does that upload, not this function: it is a memcpy into each frame
    // slot's host-visible buffer, and the frames still executing are reading theirs. It
    // therefore has to happen *after* every frame has retired, which this function cannot
    // wait for -- it runs before the frame's own fence wait. Returning the injected count
    // is what tells the caller there is something to upload.
    return static_cast<uint32_t>(completed.size());
}

void Renderer::build_geometry()
{
    std::vector<Vertex> vertices = scene_.cpu_vertices();
    std::vector<uint32_t> indices = scene_.cpu_indices();

    // Every model's geometry concatenated after the engine's own, each one's indices rebased onto
    // where its vertices landed. The base is remembered per model because the mesh records built
    // from them need it to address the right range.
    model_vertex_base_.assign(models_.size(), 0);
    for (size_t m = 0; m < models_.size(); ++m)
    {
        const uint32_t base_vertex = static_cast<uint32_t>(vertices.size());
        model_vertex_base_[m] = base_vertex;
        vertices.insert(vertices.end(), models_[m].cpu_vertices().begin(), models_[m].cpu_vertices().end());
        std::vector<uint32_t> model_indices = models_[m].cpu_indices();
        for (uint32_t& index : model_indices)
        {
            index += base_vertex;
        }
        indices.insert(indices.end(), model_indices.begin(), model_indices.end());
    }

    geometry_vertex_buffer_ =
        create_device_buffer(ctx_, vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.data(),
                             geometry_vertex_alloc_);
    geometry_index_buffer_ =
        create_device_buffer(ctx_, indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices.data(),
                             geometry_index_alloc_);
    state_.geometry_vertex_buffer = geometry_vertex_buffer_;
    state_.geometry_index_buffer = geometry_index_buffer_;
    spdlog::info("Concatenated geometry: {} verts, {} indices", vertices.size(), indices.size());
}

void Renderer::build_mesh_data()
{
    meshes_.clear();
    // Stable built-in records: cube = 0, floor = 1. Model and streamed
    // records follow, so asynchronous arrivals cannot change the floor ID.
    MeshData cube{};
    cube.counts = glm::uvec4(scene_.cube_index_count(), 0, 0, UINT32_MAX);
    cube.bounds = glm::vec4(0.0f, 0.0f, 0.0f, 0.866f);
    meshes_.push_back(cube);

    MeshData plane{};
    plane.counts = glm::uvec4(scene_.plane_index_count(), scene_.plane_index_offset(), 0, UINT32_MAX);
    plane.bounds = glm::vec4(0.0f, 0.0f, 0.0f, 22.0f); // half-diagonal of the 30x30 plane
    meshes_.push_back(plane);

    // One record per scene mesh that comes from a model, in the scene's own order: that order is
    // the mesh id every instance refers to, and scene_manager's mesh_record_id relies on it.
    //
    // The reduced-detail copies are appended after all of these rather than interleaved with
    // them. Interleaving is what the previous layout did, and it made a primitive's id depend on
    // how many LODs the primitives before it happened to have -- so a scene listing two
    // primitives addressed the first one's LOD as the second one, and rendered plausible geometry
    // at the wrong detail.
    const uint32_t first_index = scene_.total_index_count();
    struct PendingLod
    {
        uint32_t record = 0; // where the main record landed, to be pointed at its LOD
        uint32_t model = 0;
        uint32_t source = 0; // the LOD's index inside that model's own table
    };
    std::vector<PendingLod> pending_lods;
    for (const MeshDesc& desc : scene_data_.meshes)
    {
        if (desc.source != MeshDesc::Source::Model)
        {
            continue;
        }
        const auto found = model_index_.find(desc.model_path);
        if (found == model_index_.end())
        {
            spdlog::error("Scene mesh names model '{}', which was not loaded", desc.model_path);
            meshes_.push_back(MeshData{});
            continue;
        }
        const uint32_t which = found->second;
        const Model& model = models_[which];
        if (desc.model_mesh >= model.primitive_records().size())
        {
            spdlog::error("Scene mesh asks for primitive {} of model '{}', which has {}", desc.model_mesh,
                          desc.model_path, model.primitive_records().size());
            meshes_.push_back(MeshData{});
            continue;
        }
        const uint32_t record = model.primitive_records()[desc.model_mesh];
        const MeshData& source = model.meshes()[record];
        MeshData md{};
        md.counts = glm::uvec4(source.counts.x, source.counts.y + first_index, source.counts.z + model_vertex_base_[which],
                               UINT32_MAX);
        md.bounds = source.bounds;
        meshes_.push_back(md);
        if (source.counts.w != UINT32_MAX)
        {
            pending_lods.push_back({static_cast<uint32_t>(meshes_.size() - 1), which, source.counts.w});
        }
    }
    for (const PendingLod& pending : pending_lods)
    {
        const MeshData& source = models_[pending.model].meshes()[pending.source];
        MeshData lod{};
        lod.counts = glm::vec4(source.counts.x, source.counts.y + first_index, source.counts.z + model_vertex_base_[pending.model],
                               UINT32_MAX);
        lod.bounds = source.bounds;
        meshes_[pending.record].counts.w = static_cast<uint32_t>(meshes_.size());
        meshes_.push_back(lod);
    }
    // What the model section occupies, so streamed meshes can be numbered after it.
    model_record_count_ = static_cast<uint32_t>(meshes_.size()) - kModelMeshBaseId;
    // Streamed (async-loaded) meshes appended to the scene geometry.
    for (const StreamedMesh& m : scene_.streamed_meshes())
    {
        MeshData md{};
        md.counts = glm::uvec4(m.index_count, m.first_index, m.base_vertex, UINT32_MAX);
        md.bounds = m.bounds;
        meshes_.push_back(md);
    }
    mesh_data_buffer_ = create_device_buffer(ctx_, meshes_.size() * sizeof(MeshData),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, meshes_.data(), mesh_data_alloc_);
    // The scene's spatial grid is built from these bounds, and for a mesh that came
    // from a file the loader is the only thing that knows them: a builder records a
    // placeholder radius, and a placeholder radius puts every instance in a box of the
    // wrong size, which collapses or explodes the grid.
    std::vector<glm::vec4> mesh_bounds;
    mesh_bounds.reserve(meshes_.size());
    for (const MeshData& mesh : meshes_)
    {
        mesh_bounds.push_back(mesh.bounds);
    }
    scene_manager_.set_mesh_bounds(mesh_bounds);
    spdlog::info("{} mesh records in SSBO", meshes_.size());
}

void Renderer::destroy_geometry()
{
    if (mesh_data_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), mesh_data_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), mesh_data_alloc_);
        mesh_data_buffer_ = VK_NULL_HANDLE;
    }
    if (geometry_index_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), geometry_index_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), geometry_index_alloc_);
        geometry_index_buffer_ = VK_NULL_HANDLE;
    }
    if (geometry_vertex_buffer_)
    {
        vkDestroyBuffer(ctx_.device(), geometry_vertex_buffer_, nullptr);
        vmaFreeMemory(ctx_.allocator(), geometry_vertex_alloc_);
        geometry_vertex_buffer_ = VK_NULL_HANDLE;
    }
}

void Renderer::update_scene_uniforms(Frame& frame, float aspect, const glm::vec3& eye)
{
    const glm::vec3 light_dir = glm::normalize(glm::vec3(0.5f, 1.0f, 0.3f));
    const glm::mat4 view = camera_.view();

    // Frame delta and smoothed camera angular speed. Post effects that amplify
    // edge contrast (the unsharp mask) make the temporal accumulation's motion
    // transient more visible, so they are attenuated while the view turns.
    const auto now = std::chrono::steady_clock::now();
    float delta_seconds = 1.0f / 60.0f;
    if (prev_frame_time_.time_since_epoch().count() != 0)
    {
        const float measured = std::chrono::duration<float>(now - prev_frame_time_).count();
        // Clamp so a stall (shader reload, window resize) does not produce one
        // enormous delta that skews the average.
        delta_seconds = std::clamp(measured, 1.0f / 1000.0f, 0.1f);
    }
    prev_frame_time_ = now;
    state_.delta_seconds = delta_seconds;

    const glm::vec3 view_dir = glm::normalize(glm::vec3(view[0][2], view[1][2], view[2][2]));
    const float cos_angle = std::clamp(glm::dot(prev_view_dir_, view_dir), -1.0f, 1.0f);
    const float instantaneous_speed = std::acos(cos_angle) / delta_seconds;
    prev_view_dir_ = view_dir;
    // Low-pass: a single-frame spike (the first frame after a stall) should not
    // visibly switch the effect off.
    constexpr float kSpeedSmoothing = 0.15f;
    smoothed_angular_speed_ += (instantaneous_speed - smoothed_angular_speed_) * kSpeedSmoothing;
    state_.camera_angular_speed = smoothed_angular_speed_;

    // 3 cascade splits over the camera's depth range (practical log/uniform blend).
    // Both bounds come from the camera so the cascades always cover exactly what
    // the projection can see.
    const float k_near = camera_.near_plane();
    const float k_far = camera_.far_plane();
    constexpr float k_lambda = 0.5f;
    float cascade_splits_arr[3];
    for (int i = 0; i < 3; ++i)
    {
        float f = (i + 1) / 3.0f;
        float logz = k_near * std::pow(k_far / k_near, f);
        float unifz = k_near + (k_far - k_near) * f;
        cascade_splits_arr[i] = glm::mix(logz, unifz, k_lambda);
    }

    // Build an orthographic light matrix tight to each cascade's frustum slice.
    glm::mat4 light_view = glm::lookAt(light_dir * 25.0f, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::mat4 inv_view = glm::inverse(view);
    const float tan_half_v = std::tan(glm::radians(camera_.fov_degrees()) * 0.5f);
    const float tan_half_h = tan_half_v * aspect;
    glm::mat4 cascade_vps[3];
    // The projections alone, kept out of the products: the occlusion test of a cascade needs
    // the light's own Z coefficients to turn a sampled shadow depth back into a distance,
    // and view_proj[3][2] has the light's translation folded into it.
    glm::mat4 cascade_light_projs[3];
    for (int c = 0; c < 3; ++c)
    {
        float near_slice = (c == 0) ? k_near : cascade_splits_arr[c - 1];
        float far_slice = cascade_splits_arr[c];
        // 8 view-space corners of the cascade's frustum slice (view looks down -z,
        // so the near plane is at -near_slice and the far plane at -far_slice).
        glm::vec3 corners[8];
        for (int i = 0; i < 8; ++i)
        {
            float ndc_x = (i & 1) ? 1.0f : -1.0f;
            float ndc_y = (i & 2) ? 1.0f : -1.0f;
            float z = (i & 4) ? -far_slice : -near_slice;
            glm::vec3 vs(ndc_x * tan_half_h * (-z), ndc_y * tan_half_v * (-z), z);
            corners[i] = glm::vec3(inv_view * glm::vec4(vs, 1.0f));
        }
        glm::vec3 aabb_min(1e9f), aabb_max(-1e9f);
        for (const glm::vec3& corner : corners)
        {
            glm::vec3 ls = glm::vec3(light_view * glm::vec4(corner, 1.0f));
            aabb_min = glm::min(aabb_min, ls);
            aabb_max = glm::max(aabb_max, ls);
        }
        // Fit the slice with a sphere around its centre rather than using the
        // light-space AABB directly. The AABB's x/y extents depend on how the slice
        // happens to be oriented relative to the light, so they breathe as the
        // camera rotates and the cascade's texel density changes with them. A
        // single radius for both axes keeps that stable.
        const glm::vec3 slice_center_world = (corners[0] + corners[6]) * 0.5f;
        float slice_radius = 0.0f;
        for (const glm::vec3& corner : corners)
            slice_radius = std::max(slice_radius, glm::length(corner - slice_center_world));
        const glm::vec3 slice_center_light = glm::vec3(light_view * glm::vec4(slice_center_world, 1.0f));
        // Light-space Z for visible geometry is negative (in front of the light,
        // at -z). orthoRH_ZO wants positive near/far distances: closest = -maxZ,
        // farthest = -minZ. Keep a floor so the near plane isn't paper-thin.
        float near_d = std::max(-aabb_max.z, 0.1f);
        float far_d = std::max(-aabb_min.z, near_d + 10.0f); // not paper-thin

        // Stabilize the cascade in all three of the things that decide how a shadow is sampled:
        // the texel grid, its phase, and the depth range.
        //
        // The radius is rounded to a fixed world-unit step. The rounding that used to be here
        // divided the radius by a texel size *defined in terms of that radius*, which returns the
        // shadow map's resolution and rounds it to itself -- an identity, so the grid was never
        // actually quantized. The radius is in any case a rigid invariant of the slice, so what
        // this buys is only that a field-of-view change moves it in steps rather than smoothly.
        //
        // The depth range is the one that was actually moving. near_d and far_d track where the
        // slice sits along the light's axis, which changes continuously as the camera moves, and
        // they decide how the map's precision is distributed between them: a range that breathes
        // moves the depth at which a comparison flips, so a shadow's edge moves even though
        // nothing in the scene did. That is what a shadow flickering while the camera turns looks
        // like from the inside. Rounding outwards to whole world units leaves the range alone
        // until the slice really has moved, and keeps the coverage from shrinking.
        constexpr float kRadiusQuantization = 0.05f;
        constexpr float kDepthQuantization = 1.0f;
        // VKENGINE_DUMP_CASCADES prints both columns, so "the range was drifting" is a number
        // rather than a reading of the code: run it with a slow orbit and the raw column moves
        // every frame while the quantized one stays where it is.
        static const bool dump_cascades = env_enabled("VKENGINE_DUMP_CASCADES");
        const float near_raw = near_d;
        const float far_raw = far_d;
        const float radius_raw = slice_radius;
        slice_radius = std::ceil(slice_radius / kRadiusQuantization) * kRadiusQuantization;
        near_d = std::floor(near_d / kDepthQuantization) * kDepthQuantization;
        far_d = std::ceil(far_d / kDepthQuantization) * kDepthQuantization;
        if (dump_cascades)
        {
            spdlog::info("cascade {}: near {:.4f} -> {:.4f}  far {:.4f} -> {:.4f}  radius {:.4f} -> {:.4f}", c,
                         near_raw, near_d, far_raw, far_d, radius_raw, slice_radius);
        }

        const float texel_size = (2.0f * slice_radius) / static_cast<float>(config_.shadow_map_size);
        const float half_extent = slice_radius;
        const float quantized_texel = (2.0f * half_extent) / static_cast<float>(config_.shadow_map_size);
        float center_x = slice_center_light.x;
        float center_y = slice_center_light.y;
        if (quantized_texel > 0.0f)
        {
            center_x = std::round(center_x / quantized_texel) * quantized_texel;
            center_y = std::round(center_y / quantized_texel) * quantized_texel;
        }
        glm::mat4 light_proj = glm::orthoRH_ZO(center_x - half_extent, center_x + half_extent, center_y - half_extent,
                                               center_y + half_extent, near_d, far_d);
        light_proj[1][1] *= -1.0f;
        cascade_vps[c] = light_proj * light_view;
        cascade_light_projs[c] = light_proj;
    }
    state_.light_vp = cascade_vps[0];
    for (int i = 0; i < 3; ++i) state_.cascade_light_vps[i] = cascade_vps[i];

    // Per-view cull inputs. The camera view is filled below, once its jittered
    // matrix exists; the cascades cull against the light frustum so casters
    // outside the camera frustum still reach the shadow map.
    //
    // The relative depth bias both occlusion tests apply, as one value:
    // VKENGINE_OCCLUSION_BIAS is a diagnostic knob because the measured rate is an upper
    // bound whose size depends on how much slack the test is given, and reporting that
    // dependence is more honest than fixing it silently.
    const float occlusion_bias = env_float("VKENGINE_OCCLUSION_BIAS", 0.01f);

    state_.cull_views[kVkCameraCullView].count = frame.draw_count_buffer;
    state_.cull_views[kVkCameraCullView].indirect = frame.indirect_buffer;
    for (uint32_t cascade = 0; cascade < active_shadow_cascades_; ++cascade)
    {
        CullView& view = state_.cull_views[1 + cascade];
        view.view_proj = cascade_vps[cascade];
        extract_frustum_planes(cascade_vps[cascade], view.planes);
        view.count = frame.cascade_count_buffer[cascade];
        view.indirect = frame.cascade_indirect_buffer[cascade];
        // The occlusion test of a cascade needs the same things the camera's does, and one of
        // them differs in kind: the projection is orthographic, so the test derives a distance
        // from the shadow depth with the other of its two formulas and bounds an instance's
        // screen size without dividing by range. There is no second matrix any more: the
        // decision is made from this frame's shadow map with this frame's matrix, so nothing
        // has to be carried over from the frame before. z = 0: the single-sample occlusion
        // estimate needs the camera's depth buffer and has no meaning here.
        view.proj = cascade_light_projs[cascade];
        view.viewport = glm::vec4(static_cast<float>(config_.shadow_map_size),
                                  static_cast<float>(config_.shadow_map_size), 0.0f, occlusion_bias);
    }

    // TAA subpixel jitter: a Halton sequence across the pixel's sample grid, so successive
    // frames land on different subpixel positions and the history accumulator resolves them.
    //
    // The spread is the *width* of the footprint in pixels, not a radius: at 0.95 the offsets
    // run over plus or minus 0.475 of a pixel, which covers 95% of the pixel's area. One pixel is
    // the standard footprint -- wider than that starts sampling the neighbouring pixels' surfaces,
    // which blurs rather than antialiases -- so this sits within 5% of it. The 0.70 it used to be
    // was the value that actually cost something: the accumulated result could not reach the
    // pixel's own corners, so a silhouette kept a stair it could never resolve.
    //
    // What the spread does not control is how fast the accumulator converges. That is the
    // feedback, which sits at 0.96 and gives a time constant of about 25 frames whatever the
    // spread is.
    const float k_jitter_spread = env_float("VKENGINE_JITTER_SPREAD", 0.95f);
    glm::vec2 jitter_ndc(
        (halton(frame_counter_ + 1, 2) - 0.5f) * k_jitter_spread * 2.0f / static_cast<float>(swap_.extent().width),
        (halton(frame_counter_ + 1, 3) - 0.5f) * k_jitter_spread * 2.0f / static_cast<float>(swap_.extent().height));
    // VKENGINE_NO_JITTER pins the sample position. The jitter shifts the depth buffer by up
    // to half a pixel every frame, which is enough to move a coverage decision that was
    // made on the edge, so this is how "the rejection is unstable" is separated from "the
    // rejection is wrong": with no jitter and no motion, two frames' depth is identical and
    // any disagreement between them is a defect rather than a moving target. It makes TAA
    // alias (that is what the jitter is for), so it is a diagnostic, not a setting.
    static const bool no_jitter = env_enabled("VKENGINE_NO_JITTER");
    if (no_jitter)
    {
        jitter_ndc = glm::vec2(0.0f);
    }
    camera_.set_jitter(jitter_ndc);
    state_.jitter = jitter_ndc;
    // Camera::proj adds jitter to the projection's Z column; with RH clip W=-Z
    // that shifts screen UV by -jitter/2. This is the velocity of a static pixel.
    state_.jitter_velocity = (prev_jitter_ - jitter_ndc) * 0.5f;

    SceneUBO* ubo = static_cast<SceneUBO*>(frame.ubo_mapped);
    ubo->view_proj = camera_.proj(aspect) * view;
    ubo->prev_view_proj = prev_view_proj_;
    state_.prev_view_proj = prev_view_proj_;
    // The camera view's planes come from the same jittered matrix the vertex
    // shader uses, so a culled object can never be one the rasterizer would draw.
    state_.cull_views[kVkCameraCullView].view_proj = ubo->view_proj;
    // The projection, for turning a sampled depth back into a distance. The TAA jitter
    // that Camera::proj folds in lands in the matrix's x and y rows, not in the Z
    // coefficients this is read for, so the jittered matrix is the right one to hand over.
    state_.cull_views[kVkCameraCullView].proj = camera_.proj(aspect);
    // z = 1 enables the occlusion estimate for this view (it needs the camera's depth
    // buffer, which the cascades do not have); w is the relative bias the rejection applies.
    state_.cull_views[kVkCameraCullView].viewport = glm::vec4(
        static_cast<float>(state_.extent.width), static_cast<float>(state_.extent.height), 1.0f, occlusion_bias);
    extract_frustum_planes(ubo->view_proj, state_.cull_views[kVkCameraCullView].planes);
    ubo->jitter = glm::vec4(jitter_ndc, 0.0f, 0.0f);
    ubo->prev_jitter = glm::vec4(prev_jitter_, 0.0f, 0.0f);
    ubo->light_vp = cascade_vps[0];
    ubo->light_vp1 = cascade_vps[1];
    ubo->light_vp2 = cascade_vps[2];
    ubo->cascade_splits = glm::vec4(cascade_splits_arr[0], cascade_splits_arr[1], cascade_splits_arr[2],
                                    1.0f / static_cast<float>(config_.shadow_map_size)); // w = PCF texel size
    ubo->camera_pos = glm::vec4(eye, 1.0f);
    ubo->light_dir = glm::vec4(light_dir, 0.0f);
    ubo->light_color = glm::vec4(1.6f, 1.35f, 1.05f, 1.0f); // HDR intensity (warm sunlight)
    ubo->ambient = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f); // IBL intensity scale
    // misc: x = object count, y = point light count, z = tile size px, w = tiles_x
    constexpr uint32_t tile_px = 16;
    const uint32_t tiles_x = (swap_.extent().width + tile_px - 1) / tile_px;
    // misc.y carries the number of lights that were uploaded, not the number the scene
    // declares: the shaders size their loops from the buffer itself, and a second number here
    // that could disagree with it is exactly the kind of duplication that disagreed before.
    ubo->misc = glm::vec4(static_cast<float>(object_count()), static_cast<float>(light_capacity_),
                          static_cast<float>(tile_px), static_cast<float>(tiles_x));
    // The one texture slot the fragment shader needs by name. Resolved through the
    // same table that lays the bindless array out, so the two cannot drift apart.
    ubo->texture_slots =
        glm::vec4(static_cast<float>(procedural_texture_slot(ProceduralTexture::NormalMap)), 0.0f, 0.0f, 0.0f);
    // The deferred resolve reconstructs world positions from depth with this, so it has to
    // be the same jittered matrix the depth was rendered with -- see scene_ubo.glsl.
    ubo->inv_view_proj = glm::inverse(ubo->view_proj);
    // How many shadow texels the cascade edge fades over.
    //
    // The bound has to be in texels because that is the unit the map is addressed in, but what it
    // looks like is decided by how much ground a texel covers -- and the far cascade's texels
    // cover hundreds of times more than the near cascade's. 32 texels, the value this replaced,
    // was a wide band on the ground close to the camera and a hard line on the ground far from it,
    // which is exactly the combination the top-down view showed as squares.
    ubo->shadow_params = glm::vec4(env_float("VKENGINE_SHADOW_FADE_TEXELS", 128.0f), 0.0f, 0.0f, 0.0f);

    prev_view_proj_ = ubo->view_proj;
    prev_jitter_ = jitter_ndc;
}

void Renderer::draw_frame()
{
    const auto cpu_frame_start = std::chrono::steady_clock::now();
    check_shader_hot_reload();
    // The async loader is polled every frame; when a decoded mesh lands the
    // concatenated geometry and the mesh SSBO are rebuilt. The object/indirect
    // buffers are sized with kObjectCapacitySlack headroom, so this only
    // reallocates them (and rewrites the descriptor set that points at them) when
    // the scene actually outgrows the reservation.
    if (stream_async_meshes() > 0)
    {
        // The rebuild rewrites descriptors and host-visible buffers that in-flight
        // frames may still be reading, so every frame must have retired *first*.
        // Waiting on the fences is equivalent to idling the device here (this renderer
        // submits only from the frame loop) but does not stall queues the way
        // vkDeviceWaitIdle does and keeps the pattern correct if another queue is ever
        // added.
        //
        // This wait has to precede the instance -> slot and spatial grid uploads below,
        // not follow them: those are memcpy into each slot's host-visible buffer, and a
        // frame that is still executing is reading the one it was submitted with.
        std::array<VkFence, kMaxFramesInFlight> fences{};
        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) fences[i] = frames_[i].in_flight;
        VK_CHECK(
            vkWaitForFences(ctx_.device(), static_cast<uint32_t>(fences.size()), fences.data(), VK_TRUE, UINT64_MAX));

        const bool fits_reserved_capacity = object_count() <= object_capacity_;
        destroy_geometry();
        build_geometry();
        build_mesh_data();
        if (fits_reserved_capacity)
        {
            // The object buffers survived the rebuild, so the mapping they hold has to be
            // brought up to date here; create_object_buffers() does the same upload for
            // the buffers it recreates in the other branch.
            upload_instance_slots();
            upload_chunks();
            spdlog::info("Streamed mesh injected within the reserved object capacity ({} of {} slots used)",
                         object_count(), object_capacity_);
        }
        else
        {
            destroy_object_buffers();
            create_object_buffers();
        }
    }
    // Minimized or zero-size surface: there is nothing to render to. Wait for a
    // window event (restore/resize) instead of spinning or rebuilding the
    // swapchain with an invalid 0x0 extent.
    VkExtent2D fb_size = app_->framebuffer_size();
    if (app_->iconified() || fb_size.width == 0 || fb_size.height == 0 || swap_.handle() == VK_NULL_HANDLE)
    {
        glfwWaitEvents();
        return;
    }

    VkDevice device = ctx_.device();
    Frame& frame = frames_[frame_index_];
    VK_CHECK(vkWaitForFences(device, 1, &frame.in_flight, VK_TRUE, UINT64_MAX));
    ctx_.collect_uploads();
    // The query range for this frame is first written by an earlier frame; skip the
    // readback until every range has been used at least once.
    if (frame_counter_ >= kMaxFramesInFlight)
        readback_timestamps();

    VkResult result =
        vkAcquireNextImageKHR(device, swap_.handle(), UINT64_MAX, frame.image_available, VK_NULL_HANDLE, &image_index_);
    if (result == VK_ERROR_OUT_OF_DATE_KHR)
    {
        recreate_swapchain();
        return;
    }
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
    {
        VK_CHECK(result);
    }

    VK_CHECK(vkResetFences(device, 1, &frame.in_flight));
    VK_CHECK(vkResetCommandPool(device, frame.cmd_pool, 0));

    // CPU work starts here, after the acquire. vkAcquireNextImageKHR blocks until
    // the FIFO swapchain has an image to hand out, which means it waits on the GPU
    // (and on the refresh interval) - a timer spanning it measures the frame rate,
    // not the CPU cost, and would report ~16.7 ms at 60 Hz regardless of how many
    // objects the scene holds.
    const auto cpu_work_start = std::chrono::steady_clock::now();

    VkCommandBuffer cmd = frame.cmd;
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &begin_info));

    float aspect = static_cast<float>(swap_.extent().width) / static_cast<float>(std::max(1u, swap_.extent().height));
    // Consume this frame's input and move the camera BEFORE the view-projection
    // (and therefore the TAA jitter / motion vectors) is derived from it.
    // consume_input() clears the per-frame deltas so the camera does not keep
    // drifting once the user stops moving the mouse.
    update_camera(app_->consume_input());
    update_scene_uniforms(frame, aspect, camera_.eye());
    // The scene's own motion is driven by the clock, which makes two runs of the same
    // command render *different* scenes: the frame rate depends on what is being measured,
    // so "with the culling" and "without it" drift apart in scene phase as much as in work.
    // VKENGINE_FIXED_TIMESTEP replaces the clock with the frame counter, which is what makes
    // those comparisons meaningful (and is why the occlusion verification under motion is
    // done with it set).
    float scene_time = app_->time();
    if (const char* fixed_step = env_value("VKENGINE_FIXED_TIMESTEP"))
    {
        scene_time = static_cast<float>(frame_counter_) * static_cast<float>(std::atof(fixed_step));
    }
    fill_objects(frame, scene_time);
    begin_im_gui_frame();

    // Fill the per-frame render state handed to every pass.
    state_.frame = &frame;
    state_.camera = &camera_;
    state_.object_count = object_count();
    state_.object_capacity = object_capacity_;
    state_.frame_index = frame_index_;
    // Publish this slot's copies of the per-frame-in-flight resources. Everything below
    // that is indexed by frame slot exists in kMaxFramesInFlight copies, because up to
    // that many frames are executing at once and a shared copy would be overwritten by
    // one frame while another is still reading it. The passes read the slot's handles
    // out of RenderState; the fence of a slot is what retires the frame that used it.
    state_.lights_buffer = lights_buffers_[frame_index_];
    state_.tile_list_buffer = tile_list_buffers_[frame_index_];
    state_.tile_grid_buffer = tile_grid_buffers_[frame_index_];
    state_.lights_set = lights_sets_[frame_index_];
    state_.scene_set = scene_sets_[frame_index_];
    state_.shadow_image = shadow_images_[frame_index_];
    state_.shadow_view = shadow_views_[frame_index_];
    for (uint32_t cascade = 0; cascade < kMaxShadowCascades; ++cascade)
    {
        state_.shadow_cascade_views[cascade] = shadow_cascade_views_[frame_index_][cascade];
    }
    // The cull pass reads this slot's copy of the previous frame's depth; the depth copy
    // pass overwrites it later in the same frame, after the scene pass has produced a
    // depth buffer to copy.
    state_.depth_copy_image = depth_copy_images_[frame_index_];
    state_.depth_copy_view = depth_copy_views_[frame_index_];
    // This slot's Hi-Z pyramid: written later in this frame from the depth the scene pass
    // produces, read by the cull pass of the next frame that uses this slot.
    state_.hiz_image = hiz_images_[frame_index_];
    state_.hiz_view = hiz_views_[frame_index_];
    state_.hiz_sampler = hiz_sampler_;
    state_.hiz_levels = hiz_levels_;
    state_.hiz_enabled = hiz_enabled_;
    state_.hiz_cascades_enabled = hiz_cascades_enabled_;
    for (uint32_t level = 0; level < kMaxHiZLevels; ++level)
    {
        state_.hiz_level_views[level] = level < hiz_levels_ ? hiz_level_views_[frame_index_][level] : VK_NULL_HANDLE;
    }
    // The decisions: this frame's pass writes the slot this frame owns, and the cull pass
    // applies the slot before it -- the one the immediately preceding frame wrote. Casting
    // the subtraction in unsigned arithmetic is what makes it wrap to the last slot on the
    // first frame, whose contents are the all-zero buffer created for exactly that case.
    state_.hiz_decision_write_buffer = hiz_decision_buffers_[frame_index_];
    state_.hiz_decision_buffer = hiz_decision_buffers_[(frame_index_ + kMaxFramesInFlight - 1) % kMaxFramesInFlight];
    state_.hiz_decision_capacity = hiz_decision_capacity_;
    // This slot's cascade pyramids, published the same way and for the same reason: the
    // cascade cull of the next frame with this slot tests against them.
    state_.hiz_cascade_levels = hiz_cascade_levels_;
    for (uint32_t cascade = 0; cascade < kVkShadowCascades; ++cascade)
    {
        const bool live = cascade < active_shadow_cascades_ && cascade < kVkShadowCascades;
        state_.hiz_cascade_images[cascade] = live ? hiz_cascade_images_[frame_index_][cascade] : VK_NULL_HANDLE;
        state_.hiz_cascade_views[cascade] = live ? hiz_cascade_views_[frame_index_][cascade] : VK_NULL_HANDLE;
        for (uint32_t level = 0; level < kMaxHiZLevels; ++level)
        {
            state_.hiz_cascade_level_views[cascade][level] = live && level < hiz_cascade_levels_
                ? hiz_cascade_level_views_[frame_index_][cascade][level]
                : VK_NULL_HANDLE;
        }
    }
    state_.shadow_map_size = config_.shadow_map_size;
    // The layers a dump would write: what this run actually renders, so a diagnostic run
    // with fewer cascades dumps fewer layers rather than a stale one.
    shadow_dump_layers_ = rendered_shadow_cascades_;
    state_.cull_view_count = 1 + active_shadow_cascades_;
    state_.shadow_cascade_count = active_shadow_cascades_;
    state_.rendered_shadow_cascades = rendered_shadow_cascades_;
    // The motion-vector dump's staging buffer, handed to the TAA pass, which is the only place
    // the resolved velocity is still alive; the flag it sets back is what tells the save path
    // that a frame actually recorded one.
    state_.velocity_dump_written = false;
    state_.color_dump_written = false;
    // A debug view is a data display rather than an image: the bloom chain would spread one
    // channel's values into its neighbours, which is exactly what makes them unreadable.
    state_.bloom_intensity = config_.debug_view == DebugView::Final ? config_.bloom_intensity : 0.0f;
    deferred_lighting_pass_.set_debug_view(config_.debug_view);
    prepare_velocity_dump();
    prepare_color_dump();
    ResourceHandle present = build_graph(swap_.images()[image_index_], swap_.views()[image_index_]);
    graph_.set_timestamp_pool(timestamp_pool_, frame_index_ * kMaxPasses * 2);
    graph_.execute(cmd, present);
    velocity_dump_ready_ = velocity_dump_ready_ || state_.velocity_dump_written;
    color_dump_ready_ = color_dump_ready_ || state_.color_dump_written;
    taa_pass_.advance(); // next frame reads the history this frame wrote
    capture_frame(cmd, swap_.images()[image_index_]);
    dump_shadow_map(cmd);
    dump_depth(cmd);
    dump_hiz(cmd);
    VK_CHECK(vkEndCommandBuffer(cmd));

    std::array<VkSemaphoreSubmitInfo, 3> wait_infos{};
    wait_infos[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait_infos[0].semaphore = frame.image_available;
    wait_infos[0].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    uint32_t wait_count = 1;
    const uint64_t upload_value = ctx_.latest_upload_value();
    if (upload_value > 0)
    {
        wait_infos[wait_count] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        wait_infos[wait_count].semaphore = ctx_.upload_timeline();
        wait_infos[wait_count].value = upload_value;
        wait_infos[wait_count].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        ++wait_count;
    }
    // Orders each submission after the one whose cross-frame resources it reads.
    //
    // Several resources are shared by every frame in flight rather than replicated per slot, and
    // no slot fence orders the frames that touch them: the temporal history pair (which must be
    // the *immediate* predecessor's output), the occlusion decisions a frame applies (written by
    // the frame before it, and read by compute), and the depth copy the cull pass reads. Naming
    // one stage for all of them is wrong in a way that is easy to miss -- the history is read by
    // a *fragment* shader, the decisions by a compute one -- so this waits at ALL_COMMANDS.
    //
    // The cost is that a frame's compute no longer overlaps its predecessor's. That is the
    // conservative choice, and it is the correct one until each of those hand-offs can name its
    // own first consumer stage and be shown to still be ordered.
    const uint64_t history_wait_value = frame_timeline_value_;
    const uint64_t history_signal_value = ++frame_timeline_value_;
    wait_infos[wait_count] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait_infos[wait_count].semaphore = frame_timeline_;
    wait_infos[wait_count].value = history_wait_value;
    wait_infos[wait_count].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    ++wait_count;

    std::array<VkSemaphoreSubmitInfo, 2> signal_infos{};
    signal_infos[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal_infos[0].semaphore = present_semaphores_[image_index_];
    signal_infos[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    signal_infos[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal_infos[1].semaphore = frame_timeline_;
    signal_infos[1].value = history_signal_value;
    signal_infos[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cmd_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmd_info.commandBuffer = cmd;

    VkSubmitInfo2 submit_info{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit_info.waitSemaphoreInfoCount = wait_count;
    submit_info.pWaitSemaphoreInfos = wait_infos.data();
    submit_info.signalSemaphoreInfoCount = static_cast<uint32_t>(signal_infos.size());
    submit_info.pSignalSemaphoreInfos = signal_infos.data();
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &cmd_info;
    VK_CHECK(vkQueueSubmit2(ctx_.graphics_queue(), 1, &submit_info, frame.in_flight));

    // CPU work ends here, before present. vkQueuePresentKHR also blocks while the
    // FIFO swapchain has no free image.
    cpu_work_ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_work_start).count();

    VkSwapchainKHR swapchain = swap_.handle();
    VkPresentInfoKHR present_info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present_info.waitSemaphoreCount = 1;
    present_info.pWaitSemaphores = &present_semaphores_[image_index_];
    present_info.swapchainCount = 1;
    present_info.pSwapchains = &swapchain;
    present_info.pImageIndices = &image_index_;
    result = vkQueuePresentKHR(ctx_.graphics_queue(), &present_info);
    if (result != VK_SUCCESS && result != VK_ERROR_OUT_OF_DATE_KHR && result != VK_SUBOPTIMAL_KHR)
    {
        VK_CHECK(result);
    }

    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || app_->was_resized())
    {
        app_->clear_resized();
        recreate_swapchain();
    }
    // Input was already consumed at the top of this frame (see consume_input());
    // only the GLFW-level resize flag survives past present.

    frame_index_ = (frame_index_ + 1) % kMaxFramesInFlight;
    ++frame_counter_;
    cpu_frame_ms_ =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_frame_start).count();
    // Bounded sample buffer: the statistics only need enough frames for a stable
    // p95, and an unbounded vector would make a long interactive session grow
    // without limit.
    constexpr size_t kMaxFrameSamples = 20000;
    if (cpu_frame_samples_.size() < kMaxFrameSamples)
        cpu_frame_samples_.push_back(cpu_work_ms_);
}

void Renderer::print_frame_statistics() const
{
    const size_t frames = cpu_frame_samples_.size();
    if (frames == 0)
    {
        spdlog::info("STAT frames=0");
        return;
    }
    std::vector<float> sorted = cpu_frame_samples_;
    std::sort(sorted.begin(), sorted.end());
    const auto percentile = [&sorted](double fraction)
    {
        if (sorted.empty())
            return 0.0f;
        // Nearest-rank: for a tail metric the worst observed value matters more than
        // an interpolated one, and it stays comparable between runs of equal length.
        size_t index = static_cast<size_t>(fraction * static_cast<double>(sorted.size() - 1) + 0.5);
        index = std::min(index, sorted.size() - 1);
        return sorted[index];
    };
    const double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    const double mean = sum / static_cast<double>(frames);

    float gpu_total_ms = 0.0f;
    for (uint32_t i = 0; i < kMaxPasses; ++i) gpu_total_ms += pass_times_ms_[i];

    // Machine-readable single line, so runs at different --stress values can be
    // diffed and (later) scripted. cpu_ms is CPU work only (submit -> before
    // present), which is the number that grows with scene complexity.
    spdlog::info("STAT frames={} objects={} cpu_ms mean={:.3f} p50={:.3f} p95={:.3f} max={:.3f} gpu_ms={:.3f}", frames,
                 object_count(), mean, percentile(0.50), percentile(0.95), percentile(1.0), gpu_total_ms);

    // Instance bytes written per frame. This is the direct indicator for the
    // static/dynamic split: the per-object record is 208 bytes, so a full rewrite is
    // object_count * 208 and a split is the dynamic subset alone.
    const double upload_per_frame = static_cast<double>(upload_bytes_) / static_cast<double>(frames);
    spdlog::info(
        "STAT_UPLOAD bytes_per_frame={:.0f} mb_per_frame={:.2f} per_object={:.1f} static_instances={} "
        "dynamic_instances={}",
        upload_per_frame, upload_per_frame / (1024.0 * 1024.0),
        object_count() > 0 ? upload_per_frame / object_count() : 0.0, static_instance_count_, dynamic_instance_count_);

    // Cull diagnostics: the reject reasons for the camera view, printed when
    // VKENGINE_CULL_STATS is set. `occluded` is the measurement (centre point, previous
    // frame's depth, upper bound) and `hiz_rejected` is what the rejection actually did
    // with it -- the same input at two different strengths, which is what makes the pair
    // worth printing together.
    //
    // `decided` comes from the decision pass at the end of the frame and `frustum_passed` is
    // again emitted + hiz_rejected, because nothing between the light-frustum test and the
    // draw command filters.
    const bool want_cull_stats = read_env("VKENGINE_CULL_STATS").length() > 0;
    if (want_cull_stats && frames_.size() > 0)
    {
        // The counters live in host-visible memory the GPU writes, so reading them needs
        // the GPU to be done: without this wait the read lands on whichever frame
        // happened to have finished, which silently reported a zero occlusion rate for
        // any run short enough that the last frames were still in flight. The wait also
        // makes "the last frame's counters" a defined thing: the slot that frame used is
        // the one before the next slot the loop would have taken.
        VK_CHECK(vkDeviceWaitIdle(ctx_.device()));
        const uint32_t last_frame_slot = (frame_index_ + kMaxFramesInFlight - 1) % kMaxFramesInFlight;
        const auto* stats = static_cast<const uint32_t*>(frames_[last_frame_slot].cull_stats_mapped);
        if (stats != nullptr)
        {
            // One block of kCullStatCount counters per view, at view * kCullStatCount.
            const auto counter = [stats](uint32_t view, uint32_t index)
            { return stats[view * kCullStatCount + index]; };
            constexpr uint32_t kCamera = kVkCameraCullView;

            const uint32_t considered = counter(kCamera, 0);
            const uint32_t chunk_rejected = counter(kCamera, 1);
            const uint32_t sphere_rejected = counter(kCamera, 2);
            const uint32_t transparent = counter(kCamera, 3);
            const uint32_t emitted = counter(kCamera, 4);
            const uint32_t occluded = counter(kCamera, 5);
            const uint32_t hiz_rejected = counter(kCamera, 6);
            const uint32_t hiz_decided = counter(kCamera, 7);
            const uint32_t hiz_withheld = counter(kCamera, 8);
            const float chunk_share = considered > 0 ? 100.0f * static_cast<float>(chunk_rejected) / considered : 0.0f;
            // Both denominators are the instances that passed the exact frustum test:
            // nothing filters between that test and the draw command, so `emitted` counts
            // exactly those, and the decisions were made about the same set.
            const uint32_t frustum_passed = emitted + hiz_rejected;
            const float occluded_share =
                frustum_passed > 0 ? 100.0f * static_cast<float>(occluded) / frustum_passed : 0.0f;
            const float rejected_share =
                frustum_passed > 0 ? 100.0f * static_cast<float>(hiz_rejected) / frustum_passed : 0.0f;
            spdlog::info(
                "STAT_CULL slots={} chunk_rejected={} ({:.1f}%) sphere_rejected={} transparent={} "
                "frustum_passed={} emitted={} occluded={} ({:.1f}%) hiz_rejected={} ({:.1f}%)",
                considered, chunk_rejected, static_cast<double>(chunk_share), sphere_rejected, transparent,
                frustum_passed, emitted, occluded, static_cast<double>(occluded_share), hiz_rejected,
                static_cast<double>(rejected_share));
            // The decision pass runs at the end of the frame, so `decided` describes what the
            // *next* frame with this slot will apply; `withheld` is what the guard refused to
            // apply this frame because the instance had moved since its decision. The
            // transparent list has its own pair: what was decided about it (camera view only)
            // and how many entries the transparent cull emptied with those decisions.
            spdlog::info("STAT_HIZ_DECIDE decided={} withheld_moved={} transparent_decided={} transparent_culled={}",
                         hiz_decided, hiz_withheld, counter(kCamera, 9), counter(kCamera, 10));

            // The cascades, one line per cascade: the numbers that say what the shadow pass
            // was asked to draw.
            for (uint32_t cascade = 0; cascade < active_shadow_cascades_ && cascade < kVkShadowCascades; ++cascade)
            {
                const uint32_t view = 1 + cascade;
                const uint32_t c_emitted = counter(view, 4);
                const uint32_t c_rejected = counter(view, 6);
                const uint32_t c_passed = c_emitted + c_rejected;
                const float c_share = c_passed > 0 ? 100.0f * static_cast<float>(c_rejected) / c_passed : 0.0f;
                spdlog::info(
                    "STAT_CULL_CASCADE view={} slots={} frustum_passed={} emitted={} hiz_rejected={} ({:.1f}%) "
                    "decided={} withheld_moved={}",
                    view, counter(view, 0), c_passed, c_emitted, c_rejected, static_cast<double>(c_share),
                    counter(view, 7), counter(view, 8));
            }
        }
    }

    // GPU pass timings: the last frame's readback only, because the ring of query
    // ranges is read one parity at a time. Enough to say which pass dominates.
    std::string passes;
    for (uint32_t i = 0; i < kMaxPasses; ++i)
    {
        passes += fmt::format("{}={:.3f} ", kPassNames[i], pass_times_ms_[i]);
    }
    spdlog::info("STAT_GPU {}", passes);
}

ResourceHandle Renderer::build_graph(VkImage swapImage, VkImageView swapView)
{
    graph_.clear();
    graph_.set_frame_index(static_cast<uint32_t>(frame_counter_));

    // Every hand-off slot starts invalid each frame.
    //
    // A pass publishes what it produces in declare(), and a pass that does not produce anything
    // on this run's path simply never writes its slot -- so without this, a reader sees the
    // *previous* frame's handle. That handle is not merely stale: the transient pool reuses
    // memory, so it can name an image that is now something else entirely, and the frame renders
    // into the wrong attachment. The failure looks like a format mismatch several passes later,
    // which is where it was found.
    std::fill(std::begin(state_.outputs), std::end(state_.outputs), kInvalidHandle);

    // The swapchain image/view arrive per frame (after acquire).
    post_pass_.set_swapchain(swapImage, swapView);

    // Passes declare in add order; each writes its output handle into RenderState
    // so downstream passes can read the input they depend on.
    auto add = [this](Pass& pass)
    {
        graph_.add_pass(
            pass.name(), [this, &pass](ResourceBuilder& b) { pass.declare(b, state_); },
            [this, &pass](RecordContext& c) { pass.record(c, state_); });
    };
    add(cull_pass_);
    // Right after the cull pass: it applies the camera's decisions to the transparent draw
    // list the CPU built, which the scene pass then draws. It depends on nothing the cull
    // pass produces -- both read the same decisions buffer from the previous frame -- but the
    // graph orders them by their shared use of the list.
    add(transparent_cull_pass_);
    add(cluster_pass_);
    add(shadow_pass_);
    // The backdrop first, so the geometry passes load the colour and motion targets rather
    // than having to test depth to avoid destroying them.
    add(sky_pass_);
    // Both geometry paths are registered and the inactive one declares nothing, which is what
    // keeps PassId aligned with the timestamp slot: the graph numbers its queries by the order
    // passes were added, so a pass that is added on one path and not the other would shift
    // every row of the profiler by one.
    add(gbuffer_pass_);
    add(forward_depth_pass_);
    // Screen-space occlusion reads the resolved depth, so it sits between the geometry that
    // writes that depth and the pass that shades with the factor it produces.
    add(ssao_pass_);
    add(deferred_lighting_pass_);
    add(forward_color_pass_);
    add(transparent_pass_);
    // Immediately after the geometry: it copies the depth they just wrote, so the next frame's
    // cull can read it. It is not a consumer of anything downstream.
    add(depth_copy_pass_);
    // Also right after the scene pass: the pyramids are built from the depth and the shadow
    // map this frame just produced.
    add(hiz_build_pass_);
    // And immediately after the build, still inside this frame: the occlusion decisions are
    // made from those pyramids, and the next frame applies them. This is the pass that used
    // to be split between the cull pass (deciding from an old frame's depth) and a validation
    // pass (re-checking the decision against the current one).
    add(hiz_decide_pass_);
    add(taa_pass_);
    add(bloom_pass_);
    add(post_pass_);
    add(ui_pass_);

    graph_.build();
    return pass_output(state_, OutputSlot::Present);
}

} // namespace vkengine
