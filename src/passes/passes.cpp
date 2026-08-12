#include "passes/passes.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <imgui.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>

namespace vkengine
{

// ---------------------------------------------------------------------------
// CullPass
// ---------------------------------------------------------------------------

void CullPass::create(Context& ctx, RenderState& state)
{
    auto cs = compile_glsl(load_shader_file("cull.comp.glsl"), VK_SHADER_STAGE_COMPUTE_BIT, "cull.comp.glsl");
    if (cs.empty())
    {
        spdlog::critical("Failed to compile cull shader");
        std::abort();
    }
    pipeline_ = Pipeline::create_compute(ctx, cs, {state.scene_ubo_layout, state.scene_object_layout});
}

void CullPass::destroy(Context& ctx) { pipeline_.destroy(ctx.device()); }

void CullPass::declare(ResourceBuilder&, RenderState&) {}

void CullPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    // Reset the draw count before the culling pass accumulates into it.
    vkCmdFillBuffer(ctx.cmd(), frame.draw_count_buffer, 0, sizeof(uint32_t), 0);
    VkBufferMemoryBarrier2 reset_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    reset_barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    reset_barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    reset_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    reset_barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    reset_barrier.buffer = frame.draw_count_buffer;
    reset_barrier.offset = 0;
    reset_barrier.size = VK_WHOLE_SIZE;
    VkDependencyInfo reset_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    reset_dep.bufferMemoryBarrierCount = 1;
    reset_dep.pBufferMemoryBarriers = &reset_barrier;
    vkCmdPipelineBarrier2(ctx.cmd(), &reset_dep);

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.pipeline());
    VkDescriptorSet sets[2] = {frame.ubo_set, frame.object_set};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.layout(), 0, 2, sets, 0, nullptr);
    vkCmdDispatch(ctx.cmd(), (state.object_count + kWorkgroup - 1) / kWorkgroup, 1, 1);
}

// ---------------------------------------------------------------------------
// ClusterPass (tiled forward lighting)
// ---------------------------------------------------------------------------

void ClusterPass::create(Context& ctx, RenderState& state)
{
    auto cs = compile_glsl(load_shader_file("cluster.comp.glsl"), VK_SHADER_STAGE_COMPUTE_BIT, "cluster.comp.glsl");
    if (cs.empty())
    {
        spdlog::critical("Failed to compile cluster shader");
        std::abort();
    }
    VkPushConstantRange push_constant{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ClusterPC)};
    pipeline_ =
        Pipeline::create_compute(ctx, cs, {state.scene_ubo_layout, state.lights_layout}, &push_constant, 1);
}

void ClusterPass::destroy(Context& ctx) { pipeline_.destroy(ctx.device()); }

void ClusterPass::declare(ResourceBuilder&, RenderState&) {}

void ClusterPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    // The camera's vertical fov / near / far (must match Camera::proj). Used only
    // for the light -> screen-space footprint; the fragment shader derives the
    // tile from gl_FragCoord + the tile size carried in the UBO.
    constexpr float k_fov_deg = 60.0f;
    constexpr uint32_t tile_px = 16;
    float tan_half = std::tan(glm::radians(k_fov_deg * 0.5f));
    float aspect = static_cast<float>(state.extent.width) / static_cast<float>(std::max(1u, state.extent.height));
    ClusterPC pc{
        glm::vec4(static_cast<float>(state.extent.width), static_cast<float>(state.extent.height),
                  static_cast<float>(tile_px), static_cast<float>(tile_px)),
        glm::vec4(tan_half, tan_half * aspect, 0.1f, 100.0f)};

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.pipeline());
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    VkDescriptorSet sets[2] = {frame.ubo_set, state.lights_set};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.layout(), 0, 2, sets, 0, nullptr);

    uint32_t tiles_x = std::max(1u, state.extent.width / tile_px);
    uint32_t tiles_y = std::max(1u, state.extent.height / tile_px);
    vkCmdDispatch(ctx.cmd(), (tiles_x + kWorkgroup - 1) / kWorkgroup, (tiles_y + kWorkgroup - 1) / kWorkgroup, 1);

    // Make the cluster SSBO writes visible to the scene fragment shader reads.
    VkBufferMemoryBarrier2 barriers[2]{};
    for (VkBufferMemoryBarrier2& b : barriers)
    {
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        b.size = VK_WHOLE_SIZE;
    }
    barriers[0].buffer = state.tile_list_buffer;
    barriers[1].buffer = state.tile_grid_buffer;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.bufferMemoryBarrierCount = 2;
    dep.pBufferMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(ctx.cmd(), &dep);
}

// ---------------------------------------------------------------------------
// ShadowPass
// ---------------------------------------------------------------------------

void ShadowPass::create(Context& ctx, RenderState& state)
{
    auto vs = compile_glsl(load_shader_file("shadow.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "shadow.vert.glsl");
    auto fs = compile_glsl(load_shader_file("shadow.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "shadow.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile shadow shaders");
        std::abort();
    }
    VkPushConstantRange push_constant{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
    VertexLayout vertex_layout;
    vertex_layout.bindings = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
    vertex_layout.attributes = {{0, 0, VK_FORMAT_R16G16B16_SFLOAT, offsetof(Vertex, pos)}};
    pipeline_ = Pipeline::create(ctx, vs, fs, vertex_layout, {state.scene_object_layout}, &push_constant, 1, {},
                                   state.depth_format, VK_SAMPLE_COUNT_1_BIT, 1.0f, 1.0f);
}

void ShadowPass::destroy(Context& ctx) { pipeline_.destroy(ctx.device()); }

void ShadowPass::declare(ResourceBuilder& b, RenderState& state)
{
    ImageDesc desc{
        state.depth_format, {kSize, kSize}, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_SAMPLE_COUNT_1_BIT, 1, 3}; // 3 cascade layers
    shadow_handle_ = b.add_external_image("shadowMap", state.shadow_image, state.shadow_view, desc,
                                          VK_IMAGE_LAYOUT_UNDEFINED, ResourceUsage::DepthWrite);
    state.shadow_handle = shadow_handle_;
}

void ShadowPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    // Make the culling pass's buffer writes visible to the indirect draw.
    VkBufferMemoryBarrier2 barriers[2]{};
    for (VkBufferMemoryBarrier2& b : barriers)
    {
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        b.offset = 0;
        b.size = VK_WHOLE_SIZE;
    }
    barriers[0].buffer = frame.indirect_buffer;
    barriers[1].buffer = frame.draw_count_buffer;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.bufferMemoryBarrierCount = 2;
    dep.pBufferMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(ctx.cmd(), &dep);

    VkClearValue clear_depth;
    clear_depth.depthStencil = {1.0f, 0u};
    VkExtent2D extent = ctx.extent(shadow_handle_);
    VkDescriptorSet shadow_set = frame.object_set;
    VkDeviceSize zero = 0;

    // Render one depth layer per cascade, each with its own light view-projection.
    for (uint32_t c = 0; c < 3; ++c)
    {
        VkRenderingAttachmentInfo depth_att = rendering_attachment(
            state.shadow_cascade_views[c], ctx.layout(shadow_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
            VK_ATTACHMENT_STORE_OP_STORE, clear_depth);
        VkRenderingInfo rendering_info = rendering_ci(extent, nullptr, 0, &depth_att);
        vkCmdBeginRendering(ctx.cmd(), &rendering_info);
        set_viewport_and_scissor(ctx.cmd(), extent);
        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
        vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4),
                           &state.cascade_light_vps[c]);
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1, &shadow_set, 0,
                                nullptr);
        vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &state.geometry_vertex_buffer, &zero);
        vkCmdBindIndexBuffer(ctx.cmd(), state.geometry_index_buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.indirect_buffer, 0, frame.draw_count_buffer, 0,
                                      state.object_count, sizeof(VkDrawIndexedIndirectCommand));
        vkCmdEndRendering(ctx.cmd());
    }
}

// ---------------------------------------------------------------------------
// ScenePass
// ---------------------------------------------------------------------------

void ScenePass::create(Context& ctx, RenderState& state)
{
    auto vs = compile_glsl(load_shader_file("scene.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "scene.vert.glsl");
    auto fs = compile_glsl(load_shader_file("scene.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "scene.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile scene shaders");
        std::abort();
    }
    VertexLayout vertex_layout;
    vertex_layout.bindings = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
    vertex_layout.attributes = {
        {0, 0, VK_FORMAT_R16G16B16_SFLOAT, offsetof(Vertex, pos)},
        {1, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(Vertex, oct)},
        {2, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(Vertex, uv)},
    };
    std::vector<VkDescriptorSetLayout> set_layouts = {state.scene_set_layout, state.scene_ubo_layout,
                                                      state.scene_object_layout, state.lights_layout};
    pipeline_ = Pipeline::create(ctx, vs, fs, vertex_layout, set_layouts, nullptr, 0,
                                 std::vector<VkFormat>{state.color_format, state.velocity_format}, state.depth_format,
                                 state.samples);

    // Transparency pipeline: same shaders/vertex layout, but alpha-blended so
    // semi-transparent objects composite over the opaque scene.
    transparent_pipeline_ = Pipeline::create(ctx, vs, fs, vertex_layout, set_layouts, nullptr, 0,
                                             std::vector<VkFormat>{state.color_format, state.velocity_format},
                                             state.depth_format, state.samples, 0.0f, 0.0f, /*depthTest=*/true,
                                             /*blend=*/true);

    // Sky background: fullscreen triangle sampling the environment cubemap.
    auto sky_vs = compile_glsl(load_shader_file("sky.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "sky.vert.glsl");
    auto sky_fs = compile_glsl(load_shader_file("sky.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "sky.frag.glsl");
    if (sky_vs.empty() || sky_fs.empty())
    {
        spdlog::critical("Failed to compile sky shaders");
        std::abort();
    }
    VertexLayout empty_layout;
    VkPushConstantRange sky_push_constant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SkyPC)};
    sky_pipeline_ = Pipeline::create(ctx, sky_vs, sky_fs, empty_layout, {state.scene_set_layout}, &sky_push_constant, 1,
                                     std::vector<VkFormat>{state.color_format, state.velocity_format}, state.depth_format,
                                     state.samples, 0.0f, 0.0f,
                                     /*depthTest=*/false);
}

void ScenePass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    sky_pipeline_.destroy(device);
    transparent_pipeline_.destroy(device);
    pipeline_.destroy(device);
}

void ScenePass::declare(ResourceBuilder& b, RenderState& state)
{
    color_handle_ =
        b.add_image("sceneColor", {state.color_format, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, state.samples},
                   ResourceUsage::ColorWrite);
    resolve_handle_ =
        b.add_image("sceneResolve",
                   {state.color_format, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_SAMPLE_COUNT_1_BIT},
                   ResourceUsage::ColorWrite);
    velocity_color_handle_ = b.add_image(
        "velocityColor", {state.velocity_format, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, state.samples},
        ResourceUsage::ColorWrite);
    velocity_handle_ =
        b.add_image("velocityResolve",
                   {state.velocity_format, state.extent,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_1_BIT},
                   ResourceUsage::ColorWrite);
    depth_handle_ = b.add_image(
        "sceneDepth", {state.depth_format, state.extent, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, state.samples},
        ResourceUsage::DepthWrite);
    depth_resolve_handle_ = b.add_image(
        "sceneDepthResolve",
        {state.depth_format, state.extent,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_1_BIT},
        ResourceUsage::DepthWrite);
    b.read_image(state.shadow_handle, ResourceUsage::DepthRead);
    state.scene_resolve_handle = resolve_handle_;
    state.scene_velocity_handle = velocity_handle_;
    state.scene_depth_resolve_handle = depth_resolve_handle_;
}

void ScenePass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    VkClearValue clear_color;
    clear_color.color = {{0.02f, 0.02f, 0.05f, 1.0f}};
    VkClearValue clear_velocity;
    clear_velocity.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    VkClearValue clear_depth;
    clear_depth.depthStencil = {1.0f, 0u};
    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(color_handle_), ctx.layout(color_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_DONT_CARE, clear_color);
    color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    color_att.resolveImageView = ctx.image_view(resolve_handle_);
    color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkRenderingAttachmentInfo velocity_att =
        rendering_attachment(ctx.image_view(velocity_color_handle_), ctx.layout(velocity_color_handle_),
                            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE, clear_velocity);
    velocity_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    velocity_att.resolveImageView = ctx.image_view(velocity_handle_);
    velocity_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkRenderingAttachmentInfo depth_att =
        rendering_attachment(ctx.image_view(depth_handle_), ctx.layout(depth_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_DONT_CARE, clear_depth);
    depth_att.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    depth_att.resolveImageView = ctx.image_view(depth_resolve_handle_);
    depth_att.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkRenderingAttachmentInfo attachments[2] = {color_att, velocity_att};
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(color_handle_), attachments, 2, &depth_att);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(color_handle_));

    // Sky background first: fullscreen triangle, no depth test/write.
    float aspect = static_cast<float>(state.extent.width) / static_cast<float>(std::max(1u, state.extent.height));
    glm::mat4 inv_view_proj = glm::inverse(state.camera->proj(aspect) * state.camera->view());
    SkyPC sky_pc{
        inv_view_proj, glm::vec4(state.camera->eye(), 1.0f),
        glm::vec4(static_cast<float>(state.extent.width), static_cast<float>(state.extent.height), 0.0f, 0.0f)};
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipeline_.pipeline());
    vkCmdPushConstants(ctx.cmd(), sky_pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(sky_pc), &sky_pc);
    VkDescriptorSet sky_set = state.scene_set;
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipeline_.layout(), 0, 1, &sky_set, 0,
                            nullptr);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
    VkDescriptorSet scene_sets[4] = {state.scene_set, frame.ubo_set, frame.object_set, state.lights_set};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 4, scene_sets, 0,
                            nullptr);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &state.geometry_vertex_buffer, &zero);
    vkCmdBindIndexBuffer(ctx.cmd(), state.geometry_index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.indirect_buffer, 0, frame.draw_count_buffer, 0, state.object_count,
                                  sizeof(VkDrawIndexedIndirectCommand));

    // Transparent pass: alpha-blended, back-to-front sorted draws (host-written
    // commands + count at the end of the buffer). Reuses the same vertex/index/
    // ObjectData bindings; only the pipeline and indirect list change.
    if (frame.transparent_count > 0)
    {
        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, transparent_pipeline_.pipeline());
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, transparent_pipeline_.layout(), 0, 4,
                                scene_sets, 0, nullptr);
        uint32_t count_offset = state.object_count * sizeof(VkDrawIndexedIndirectCommand);
        vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.transparent_indirect_buffer, 0, frame.transparent_indirect_buffer,
                                      count_offset, frame.transparent_count, sizeof(VkDrawIndexedIndirectCommand));
    }

    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// TaaPass
// ---------------------------------------------------------------------------

void TaaPass::create(Context& ctx, RenderState& state)
{
    VkDevice device = ctx.device();
    ctx_ = &ctx;

    VkDescriptorSetLayoutBinding bindings[3] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        desc_set_layout_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
    };
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 3;
    layout_ci.pBindings = bindings;
    vkCreateDescriptorSetLayout(device, &layout_ci, nullptr, &set_layout_);
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * 3};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool_);
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout_;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        vkAllocateDescriptorSets(device, &alloc_info, &sets_[i]);
    }

    auto vs = compile_glsl(load_shader_file("taa.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "taa.vert.glsl");
    auto fs = compile_glsl(load_shader_file("taa.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "taa.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile taa shaders");
        std::abort();
    }
    VertexLayout empty_layout;
    pipeline_ = Pipeline::create(ctx, vs, fs, empty_layout, {set_layout_}, nullptr, 0,
                                 std::vector<VkFormat>{state.color_format, state.color_format}, VK_FORMAT_UNDEFINED,
                                 VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    vkCreateSampler(device, &sampler_info, nullptr, &sampler_);

    // Ping-pong history images, presented in the layouts the first frame expects:
    // history[0] is read first (COLOR_ATTACHMENT), history[1] is written first.
    for (int i = 0; i < 2; ++i)
    {
        VkImageCreateInfo image_info =
            image_ci(state.color_format, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        VmaAllocationCreateInfo image_alloc_info{};
        image_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        vmaCreateImage(ctx.allocator(), &image_info, &image_alloc_info, &history_[i], &history_alloc_[i], nullptr);
        VkImageViewCreateInfo view_info = image_view_ci(history_[i], state.color_format, VK_IMAGE_ASPECT_COLOR_BIT);
        vkCreateImageView(device, &view_info, nullptr, &history_view_[i]);
    }
    ctx.immediate_submit(
        [&](VkCommandBuffer cmd)
        {
            VkImageMemoryBarrier2 barriers[2]{};
            for (VkImageMemoryBarrier2& b : barriers)
            {
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            barriers[0].image = history_[0];
            barriers[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barriers[1].image = history_[1];
            barriers[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = 2;
            dep.pImageMemoryBarriers = barriers;
            vkCmdPipelineBarrier2(cmd, &dep);
        });
    history_index_ = 0;
}

void TaaPass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    for (int i = 0; i < 2; ++i)
    {
        if (history_view_[i])
            vkDestroyImageView(device, history_view_[i], nullptr);
        if (history_[i])
        {
            vkDestroyImage(device, history_[i], nullptr);
            vmaFreeMemory(ctx.allocator(), history_alloc_[i]);
        }
    }
    if (pool_)
        vkDestroyDescriptorPool(device, pool_, nullptr);
    if (set_layout_)
        vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
    if (sampler_)
        vkDestroySampler(device, sampler_, nullptr);
    pipeline_.destroy(device);
}

void TaaPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.read_image(state.scene_resolve_handle, ResourceUsage::ShaderRead);
    b.read_image(state.scene_velocity_handle, ResourceUsage::ShaderRead);
    ImageDesc history_desc{state.color_format, state.extent,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    history_read_ =
        b.add_external_image("taaHistoryRead", history_[history_index_], history_view_[history_index_], history_desc,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, ResourceUsage::ShaderRead);
    history_write_ =
        b.add_external_image("taaHistoryWrite", history_[1 - history_index_], history_view_[1 - history_index_],
                           history_desc, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ResourceUsage::ColorWrite);
    output_handle_ =
        b.add_image("taaOutput",
                   {state.color_format, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_SAMPLE_COUNT_1_BIT},
                   ResourceUsage::ColorWrite);
    state.taa_output_handle = output_handle_;
}

void TaaPass::record(RecordContext& ctx, RenderState& state)
{
    VkDescriptorImageInfo current_info{sampler_, ctx.image_view(state.scene_resolve_handle),
                                       ctx.layout(state.scene_resolve_handle)};
    VkDescriptorImageInfo velocity_info{sampler_, ctx.image_view(state.scene_velocity_handle),
                                        ctx.layout(state.scene_velocity_handle)};
    VkDescriptorImageInfo history_info{sampler_, ctx.image_view(history_read_), ctx.layout(history_read_)};
    VkDescriptorImageInfo image_infos[3] = {current_info, velocity_info, history_info};
    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; ++i)
    {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = sets_[state.frame_index];
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &image_infos[i];
    }
    vkUpdateDescriptorSets(ctx_->device(), 3, writes, 0, nullptr);

    VkClearValue clear_color;
    clear_color.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(output_handle_), ctx.layout(output_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_STORE, clear_color);
    VkRenderingAttachmentInfo history_att =
        rendering_attachment(ctx.image_view(history_write_), ctx.layout(history_write_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_STORE, clear_color);
    VkRenderingAttachmentInfo attachments[2] = {color_att, history_att};
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(output_handle_), attachments, 2, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(output_handle_));
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1,
                            &sets_[state.frame_index], 0, nullptr);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// SsaoPass
// ---------------------------------------------------------------------------

void SsaoPass::create(Context& ctx, RenderState& state)
{
    VkDevice device = ctx.device();
    ctx_ = &ctx;

    VkDescriptorSetLayoutBinding binding =
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 1;
    layout_ci.pBindings = &binding;
    vkCreateDescriptorSetLayout(device, &layout_ci, nullptr, &set_layout_);
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool_);
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout_;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        vkAllocateDescriptorSets(device, &alloc_info, &sets_[i]);
    }

    auto vs = compile_glsl(load_shader_file("post.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
    auto fs = compile_glsl(load_shader_file("ssao.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "ssao.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile ssao shaders");
        std::abort();
    }
    VertexLayout empty_layout;
    VkPushConstantRange push_constant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SsaoPC)};
    pipeline_ = Pipeline::create(ctx, vs, fs, empty_layout, {set_layout_}, &push_constant, 1,
                                 std::vector<VkFormat>{state.ao_format}, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    vkCreateSampler(device, &sampler_info, nullptr, &sampler_);
}

void SsaoPass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    if (pool_)
        vkDestroyDescriptorPool(device, pool_, nullptr);
    if (set_layout_)
        vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
    if (sampler_)
        vkDestroySampler(device, sampler_, nullptr);
    pipeline_.destroy(device);
}

void SsaoPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.read_image(state.scene_depth_resolve_handle, ResourceUsage::DepthRead);
    ao_handle_ = b.add_image("ssaoAO",
                             {state.ao_format, state.extent,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_1_BIT},
                             ResourceUsage::ColorWrite);
    state.ao_handle = ao_handle_;
}

void SsaoPass::record(RecordContext& ctx, RenderState& state)
{
    VkDescriptorImageInfo image_info{sampler_, ctx.image_view(state.scene_depth_resolve_handle),
                                     ctx.layout(state.scene_depth_resolve_handle)};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = sets_[state.frame_index];
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image_info;
    vkUpdateDescriptorSets(ctx_->device(), 1, &write, 0, nullptr);

    VkClearValue clear_color;
    clear_color.color = {{1.0f, 1.0f, 1.0f, 1.0f}};
    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(ao_handle_), ctx.layout(ao_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_STORE, clear_color);
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(ao_handle_), &color_att, 1, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(ao_handle_));
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1,
                            &sets_[state.frame_index], 0, nullptr);
    float aspect = static_cast<float>(state.extent.width) / static_cast<float>(std::max(1u, state.extent.height));
    SsaoPC pc{
        glm::vec4(static_cast<float>(state.extent.width), static_cast<float>(state.extent.height),
                  1.0f / static_cast<float>(state.extent.width), 1.0f / static_cast<float>(state.extent.height)),
        glm::vec4(std::tan(glm::radians(30.0f)), std::tan(glm::radians(30.0f)) * aspect, 0.1f, 100.0f),
        glm::vec4(0.3f, 1.0f, 0.02f, 0.0f)};
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// PostPass
// ---------------------------------------------------------------------------

void PostPass::create(Context& ctx, RenderState& state)
{
    VkDevice device = ctx.device();
    ctx_ = &ctx;

    VkDescriptorSetLayoutBinding bindings[2] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
    };
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 2;
    layout_ci.pBindings = bindings;
    vkCreateDescriptorSetLayout(device, &layout_ci, nullptr, &set_layout_);
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * 2};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool_);
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout_;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        vkAllocateDescriptorSets(device, &alloc_info, &sets_[i]);
    }

    auto vs = compile_glsl(load_shader_file("post.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
    auto fs = compile_glsl(load_shader_file("post.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "post.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile post shaders");
        std::abort();
    }
    VertexLayout empty_layout;
    struct PostParams
    {
        glm::vec4 params;  // exposure, bloom intensity, bloom threshold, unused
        glm::vec4 grade;   // contrast, saturation, bloom radius px, unused
        glm::vec4 sharpen; // sharpen amount, 0,0,0
    };
    static_assert(sizeof(PostParams) == 48);
    VkPushConstantRange push_constant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostParams)};
    pipeline_ = Pipeline::create(ctx, vs, fs, empty_layout, {set_layout_}, &push_constant, 1,
                                  std::vector<VkFormat>{state.swap_format}, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    vkCreateSampler(device, &sampler_info, nullptr, &sampler_);
}

void PostPass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    if (pool_)
        vkDestroyDescriptorPool(device, pool_, nullptr);
    if (set_layout_)
        vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
    if (sampler_)
        vkDestroySampler(device, sampler_, nullptr);
    pipeline_.destroy(device);
}

void PostPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.read_image(state.taa_output_handle, ResourceUsage::ShaderRead);
    b.read_image(state.ao_handle, ResourceUsage::ShaderRead);
    ImageDesc swap_desc{state.swap_format, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    present_handle_ = b.add_external_image("swapchain", swap_image_, swap_view_, swap_desc, VK_IMAGE_LAYOUT_UNDEFINED,
                                         ResourceUsage::ColorWrite);
    state.present_handle = present_handle_;
}

void PostPass::record(RecordContext& ctx, RenderState& state)
{
    VkDescriptorImageInfo image_info{sampler_, ctx.image_view(state.taa_output_handle),
                                     ctx.layout(state.taa_output_handle)};
    VkDescriptorImageInfo ao_info{sampler_, ctx.image_view(state.ao_handle), ctx.layout(state.ao_handle)};
    VkWriteDescriptorSet writes[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[state.frame_index], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &image_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[state.frame_index], 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ao_info, nullptr, nullptr},
    };
    vkUpdateDescriptorSets(ctx_->device(), 2, writes, 0, nullptr);

    VkClearValue clear_color;
    clear_color.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(present_handle_), ctx.layout(present_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_STORE, clear_color);
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(present_handle_), &color_att, 1, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(present_handle_));
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1,
                            &sets_[state.frame_index], 0, nullptr);
    struct PostParams
    {
        glm::vec4 params;
        glm::vec4 grade;
        glm::vec4 sharpen;
    };
    PostParams params{};
    params.params = glm::vec4(state.exposure, 0.45f, 0.9f, 0.40f); // exposure, bloom int, bloom thresh, ao strength
    params.grade = glm::vec4(1.02f, 1.08f, 2.0f, 0.0f); // contrast, saturation, bloom radius px
    params.sharpen = glm::vec4(0.25f, 0.0f, 0.0f, 0.0f); // sharpen amount
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(params), &params);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// UiPass
// ---------------------------------------------------------------------------

void UiPass::create(Context&, RenderState&) {}
void UiPass::destroy(Context&) {}
void UiPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.write_image(state.present_handle, ResourceUsage::ColorWrite);
}
void UiPass::record(RecordContext& ctx, RenderState& state)
{
    VkClearValue clear_color;
    clear_color.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(state.present_handle), ctx.layout(state.present_handle),
                            VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, clear_color);
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(state.present_handle), &color_att, 1, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), ctx.cmd());
    vkCmdEndRendering(ctx.cmd());
}

} // namespace vkengine
