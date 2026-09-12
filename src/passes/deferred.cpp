#include "passes/deferred.hpp"

#include "backend/scene.hpp"
#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"
#include "passes/pass_utils.hpp"

#include <cstdlib>

namespace vkengine
{

namespace
{

    VertexLayout scene_vertex_layout()
    {
        VertexLayout layout;
        layout.bindings = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
        layout.attributes = {
            {0, 0, VK_FORMAT_R16G16B16_SFLOAT, offsetof(Vertex, pos)},
            {1, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(Vertex, oct)},
            {2, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(Vertex, uv)},
        };
        return layout;
    }

} // namespace

// ---------------------------------------------------------------------------
// GBufferPass
// ---------------------------------------------------------------------------

void GBufferPass::create(Context& ctx, RenderState& state)
{
    if (state.render_path != RenderPath::Deferred)
    {
        return;
    }
    auto vs = compile_glsl(load_shader_file("geometry.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "geometry.vert.glsl");
    auto fs = compile_glsl(load_shader_file("gbuffer.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "gbuffer.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile the G-Buffer shaders");
        std::abort();
    }

    GraphicsPipelineDesc desc;
    desc.vertex_shader = &vs;
    desc.fragment_shader = &fs;
    desc.vertex_layout = scene_vertex_layout();
    desc.set_layouts = {state.scene_set_layout, state.scene_ubo_layout, state.scene_object_layout, state.lights_layout};
    desc.color_formats = {state.gbuffer_base_format, state.gbuffer_surface_format, state.gbuffer_emission_format,
                          state.velocity_format};
    desc.depth_format = state.depth_format;
    // The G-Buffer is recorded at one sample per pixel: the material resolve that makes it
    // useful is a per-pixel operation, and multisampling it would either shade every sample
    // (which is what the forward path does, with none of the deferred path's benefits) or need
    // a per-sample resolve of four targets. Edges are the temporal pass's job here.
    desc.samples = VK_SAMPLE_COUNT_1_BIT;
    desc.depth_test = true;
    desc.depth_write = true;
    pipeline_ = Pipeline::create(ctx, desc);
}

void GBufferPass::destroy(Context& ctx) { pipeline_.destroy(ctx.device()); }

void GBufferPass::declare(ResourceBuilder& b, RenderState& state)
{
    if (state.render_path != RenderPath::Deferred)
    {
        return;
    }
    Frame& frame = *state.frame;
    const VkImageUsageFlags sampled_color = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    base_handle_ =
        b.add_image("gbufferBase", {state.gbuffer_base_format, state.extent, sampled_color, VK_SAMPLE_COUNT_1_BIT},
                    ResourceUsage::ColorWrite);
    surface_handle_ = b.add_image("gbufferSurface",
                                  {state.gbuffer_surface_format, state.extent, sampled_color, VK_SAMPLE_COUNT_1_BIT},
                                  ResourceUsage::ColorWrite);
    emission_handle_ = b.add_image("gbufferEmission",
                                   {state.gbuffer_emission_format, state.extent, sampled_color, VK_SAMPLE_COUNT_1_BIT},
                                   ResourceUsage::ColorWrite);
    depth_handle_ = b.add_image(
        "sceneDepth",
        {state.depth_format, state.extent,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         VK_SAMPLE_COUNT_1_BIT},
        ResourceUsage::DepthWrite);
    // The backdrop has already written the motion vectors; this pass loads them and writes over
    // exactly the pixels it covers, so the background's vector survives where no geometry is.
    b.read_image(pass_output(state, OutputSlot::SceneVelocity), ResourceUsage::ColorLoadWrite);
    b.read_image(pass_output(state, OutputSlot::ShadowMap), ResourceUsage::DepthRead);
    b.read_buffer(frame.indirect_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.draw_count_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.object_buffer, BufferUsage::StorageRead);

    pass_output(state, OutputSlot::GBufferBase) = base_handle_;
    pass_output(state, OutputSlot::GBufferSurface) = surface_handle_;
    pass_output(state, OutputSlot::GBufferEmission) = emission_handle_;
    pass_output(state, OutputSlot::SceneDepth) = depth_handle_;
    // Recorded at one sample, so the attachment the colour passes test against is this image.
    pass_output(state, OutputSlot::SceneDepthAttachment) = depth_handle_;
}

void GBufferPass::record(RecordContext& ctx, RenderState& state)
{
    if (state.render_path != RenderPath::Deferred)
    {
        return;
    }
    Frame& frame = *state.frame;
    VkClearValue clear_gbuffer;
    clear_gbuffer.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    VkClearValue clear_emission;
    clear_emission.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    VkClearValue clear_depth;
    clear_depth.depthStencil = {1.0f, 0u};

    VkRenderingAttachmentInfo attachments[4];
    attachments[0] = rendering_attachment(ctx.image_view(base_handle_), ctx.layout(base_handle_),
                                          VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clear_gbuffer);
    attachments[1] = rendering_attachment(ctx.image_view(surface_handle_), ctx.layout(surface_handle_),
                                          VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clear_gbuffer);
    attachments[2] = rendering_attachment(ctx.image_view(emission_handle_), ctx.layout(emission_handle_),
                                          VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clear_emission);
    const ResourceHandle velocity = pass_output(state, OutputSlot::SceneVelocity);
    attachments[3] = rendering_attachment(ctx.image_view(velocity), ctx.layout(velocity), VK_ATTACHMENT_LOAD_OP_LOAD,
                                          VK_ATTACHMENT_STORE_OP_STORE, VkClearValue{});
    VkRenderingAttachmentInfo depth_att =
        rendering_attachment(ctx.image_view(depth_handle_), ctx.layout(depth_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                             VK_ATTACHMENT_STORE_OP_STORE, clear_depth);

    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(base_handle_), attachments, 4, &depth_att);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(base_handle_));

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
    const VkDescriptorSet sets[4] = {state.scene_set, frame.ubo_set, frame.object_set, state.lights_set};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 4, sets, 0, nullptr);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &state.geometry_vertex_buffer, &zero);
    vkCmdBindIndexBuffer(ctx.cmd(), state.geometry_index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.indirect_buffer, 0, frame.draw_count_buffer, 0, state.object_count,
                                  sizeof(VkDrawIndexedIndirectCommand));
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// DeferredLightingPass
// ---------------------------------------------------------------------------

void DeferredLightingPass::create(Context& ctx, RenderState& state)
{
    if (state.render_path != RenderPath::Deferred)
    {
        return;
    }
    ctx_ = &ctx;
    auto vs = compile_glsl(load_shader_file("post.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
    auto fs = compile_glsl(load_shader_file("deferred_lighting.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT,
                           "deferred_lighting.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile the deferred lighting shaders");
        std::abort();
    }

    // Five combined image samplers: the three G-Buffer targets, the depth the world position is
    // reconstructed from, and the ambient occlusion factor.
    VkDescriptorSetLayoutBinding bindings[5]{};
    for (uint32_t i = 0; i < 5; ++i)
    {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 5;
    layout_ci.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &layout_ci, nullptr, &gbuffer_set_layout_));

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5 * kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pool_ci, nullptr, &gbuffer_pool_));

    std::array<VkDescriptorSetLayout, kMaxFramesInFlight> layouts{};
    layouts.fill(gbuffer_set_layout_);
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = gbuffer_pool_;
    alloc.descriptorSetCount = kMaxFramesInFlight;
    alloc.pSetLayouts = layouts.data();
    VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc, gbuffer_sets_.data()));

    // The pipeline layout has to name a layout for every set index the shader declares, and the
    // default layout has no bindings at all. Sets 2 and 4 hold the instance records and the
    // occlusion set, neither of which a full-screen shading pass reads.
    VkDescriptorSetLayoutCreateInfo empty_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &empty_ci, nullptr, &empty_set_layout_));

    GraphicsPipelineDesc desc;
    desc.vertex_shader = &vs;
    desc.fragment_shader = &fs;
    desc.set_layouts = {state.scene_set_layout, state.scene_ubo_layout, empty_set_layout_,
                        state.lights_layout,    empty_set_layout_,      gbuffer_set_layout_};
    desc.push_constants = {{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(LightingPC)}};
    desc.color_formats = {state.color_format};
    desc.depth_format = VK_FORMAT_UNDEFINED;
    desc.samples = VK_SAMPLE_COUNT_1_BIT;
    desc.depth_test = false;
    desc.depth_write = false;
    desc.cull_mode = VK_CULL_MODE_NONE;
    pipeline_ = Pipeline::create(ctx, desc);
}

void DeferredLightingPass::destroy(Context& ctx)
{
    pipeline_.destroy(ctx.device());
    if (gbuffer_pool_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorPool(ctx.device(), gbuffer_pool_, nullptr);
        gbuffer_pool_ = VK_NULL_HANDLE;
    }
    if (gbuffer_set_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorSetLayout(ctx.device(), gbuffer_set_layout_, nullptr);
        gbuffer_set_layout_ = VK_NULL_HANDLE;
    }
    if (empty_set_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorSetLayout(ctx.device(), empty_set_layout_, nullptr);
        empty_set_layout_ = VK_NULL_HANDLE;
    }
}

void DeferredLightingPass::declare(ResourceBuilder& b, RenderState& state)
{
    if (state.render_path != RenderPath::Deferred)
    {
        return;
    }
    base_handle_ = pass_output(state, OutputSlot::GBufferBase);
    surface_handle_ = pass_output(state, OutputSlot::GBufferSurface);
    emission_handle_ = pass_output(state, OutputSlot::GBufferEmission);
    depth_handle_ = pass_output(state, OutputSlot::SceneDepth);

    // Load, not clear: the backdrop is already here, and this pass writes only the pixels the
    // G-Buffer recorded a surface for.
    b.write_image(pass_output(state, OutputSlot::SceneColor), ResourceUsage::ColorLoadWrite);
    b.read_image(base_handle_, ResourceUsage::ShaderRead);
    b.read_image(surface_handle_, ResourceUsage::ShaderRead);
    b.read_image(emission_handle_, ResourceUsage::ShaderRead);
    b.read_image(depth_handle_, ResourceUsage::ShaderRead);
    b.read_image(pass_output(state, OutputSlot::Ao), ResourceUsage::ShaderRead);
    b.read_image(pass_output(state, OutputSlot::ShadowMap), ResourceUsage::DepthRead);
    b.read_buffer(state.tile_list_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.tile_grid_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.lights_buffer, BufferUsage::StorageRead);
}

void DeferredLightingPass::record(RecordContext& ctx, RenderState& state)
{
    if (state.render_path != RenderPath::Deferred)
    {
        return;
    }
    Frame& frame = *state.frame;
    const ResourceHandle color = pass_output(state, OutputSlot::SceneColor);
    const ResourceHandle ao = pass_output(state, OutputSlot::Ao);

    const VkDescriptorImageInfo infos[5] = {
        {state.linear_sampler, ctx.image_view(base_handle_), ctx.layout(base_handle_)},
        {state.linear_sampler, ctx.image_view(surface_handle_), ctx.layout(surface_handle_)},
        {state.linear_sampler, ctx.image_view(emission_handle_), ctx.layout(emission_handle_)},
        {state.linear_sampler, ctx.image_view(depth_handle_), ctx.layout(depth_handle_)},
        {state.linear_sampler, ctx.image_view(ao), ctx.layout(ao)},
    };
    update_set_if_changed(ctx_->device(), gbuffer_sets_[state.frame_index], infos, 5,
                          cached_views_[state.frame_index].data(), cached_layouts_[state.frame_index].data());

    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(color), ctx.layout(color), VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_STORE, VkClearValue{});
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(color), &color_att, 1, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(color));

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
    const VkDescriptorSet sets[6] = {state.scene_set,  frame.ubo_set,  VK_NULL_HANDLE,
                                     state.lights_set, VK_NULL_HANDLE, gbuffer_sets_[state.frame_index]};
    // Only the sets with bindings are bound; the two empty ones are still part of the layout, so
    // their indices are simply skipped rather than renumbered.
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1, &sets[0], 0, nullptr);
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 1, 1, &sets[1], 0, nullptr);
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 3, 1, &sets[3], 0, nullptr);
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 5, 1, &sets[5], 0, nullptr);
    const LightingPC pc{debug_view_};
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
}

} // namespace vkengine
