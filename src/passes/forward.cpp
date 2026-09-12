#include "passes/forward.hpp"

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

    // The vertex layout every geometry pass binds, in one place: the G-Buffer, the depth
    // prepass, the forward colour pass and the shadow cascades all draw the same buffers, and
    // a layout that differed between them would read the wrong attribute without failing.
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

    // Issue the geometry draws of the opaque list. Shared by the G-Buffer, the depth prepass
    // and the forward colour pass: they differ in what they write, not in what they draw.
    void draw_opaque_list(RecordContext& ctx, RenderState& state, const Pipeline& pipeline, const VkDescriptorSet* sets,
                          uint32_t set_count)
    {
        Frame& frame = *state.frame;
        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.pipeline());
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.layout(), 0, set_count, sets, 0,
                                nullptr);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &state.geometry_vertex_buffer, &zero);
        vkCmdBindIndexBuffer(ctx.cmd(), state.geometry_index_buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.indirect_buffer, 0, frame.draw_count_buffer, 0,
                                      state.object_count, sizeof(VkDrawIndexedIndirectCommand));
    }

    float render_aspect(const RenderState& state)
    {
        return static_cast<float>(state.extent.width) / static_cast<float>(std::max(1u, state.extent.height));
    }

} // namespace

// ---------------------------------------------------------------------------
// SkyPass
// ---------------------------------------------------------------------------

void SkyPass::create(Context& ctx, RenderState& state)
{
    auto vs = compile_glsl(load_shader_file("sky.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "sky.vert.glsl");
    auto fs = compile_glsl(load_shader_file("sky.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "sky.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile sky shaders");
        std::abort();
    }

    GraphicsPipelineDesc desc;
    desc.vertex_shader = &vs;
    desc.fragment_shader = &fs;
    desc.set_layouts = {state.scene_set_layout};
    desc.push_constants = {{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SkyPC)}};
    desc.color_formats = {state.color_format, state.velocity_format};
    desc.depth_format = VK_FORMAT_UNDEFINED;
    desc.samples = state.samples;
    desc.depth_test = false;
    desc.depth_write = false;
    desc.cull_mode = VK_CULL_MODE_NONE;
    pipeline_ = Pipeline::create(ctx, desc);
}

void SkyPass::destroy(Context& ctx) { pipeline_.destroy(ctx.device()); }

void SkyPass::declare(ResourceBuilder& b, RenderState& state)
{
    const bool multisampled = state.samples > 1;
    color_handle_ = b.add_image("sceneColor",
                                {state.color_format, state.extent,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, state.samples},
                                ResourceUsage::ColorWrite);
    velocity_handle_ =
        b.add_image("sceneVelocity",
                    {state.velocity_format, state.extent,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     state.samples},
                    ResourceUsage::ColorWrite);
    if (multisampled)
    {
        // The multisampled attachments need somewhere to resolve to, and only this pass knows
        // whether the frame is multisampled at all. The transparent pass performs the resolve,
        // because it is the last writer of both.
        color_resolve_handle_ =
            b.add_image("sceneColorResolve",
                        {state.color_format, state.extent,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_1_BIT},
                        ResourceUsage::ColorWrite);
        velocity_resolve_handle_ = b.add_image(
            "sceneVelocityResolve",
            {state.velocity_format, state.extent,
             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
             VK_SAMPLE_COUNT_1_BIT},
            ResourceUsage::ColorWrite);
        pass_output(state, OutputSlot::SceneColorResolve) = color_resolve_handle_;
        pass_output(state, OutputSlot::SceneVelocityResolve) = velocity_resolve_handle_;
    }
    // The shading passes and the transparent pass read these back, so what they see is the
    // multisampled attachment they have to write; the transparent pass republishes the
    // resolved image once it has resolved it.
    pass_output(state, OutputSlot::SceneColor) = color_handle_;
    pass_output(state, OutputSlot::SceneVelocity) = velocity_handle_;
}

void SkyPass::record(RecordContext& ctx, RenderState& state)
{
    // The HDR target's alpha starts at zero and accumulates the transparent coverage drawn
    // later; a clear of one would make every pixel look fully covered to the temporal pass.
    VkClearValue clear_color;
    clear_color.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    VkClearValue clear_velocity;
    clear_velocity.color = {{0.0f, 0.0f, 0.0f, 0.0f}};

    VkRenderingAttachmentInfo attachments[2];
    attachments[0] = rendering_attachment(ctx.image_view(color_handle_), ctx.layout(color_handle_),
                                          VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clear_color);
    attachments[1] = rendering_attachment(ctx.image_view(velocity_handle_), ctx.layout(velocity_handle_),
                                          VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clear_velocity);
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(color_handle_), attachments, 2, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(color_handle_));

    const glm::mat4 inv_view_proj = glm::inverse(state.camera->proj(render_aspect(state)) * state.camera->view());
    SkyPC pc{inv_view_proj, state.prev_view_proj};
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    VkDescriptorSet set = state.scene_set;
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1, &set, 0, nullptr);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// ForwardDepthPass
// ---------------------------------------------------------------------------

void ForwardDepthPass::create(Context& ctx, RenderState& state)
{
    if (state.render_path != RenderPath::Forward)
    {
        return;
    }
    auto vs = compile_glsl(load_shader_file("geometry.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "geometry.vert.glsl");
    auto fs = compile_glsl(load_shader_file("mask_discard.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT,
                           "mask_discard.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile the depth prepass shaders");
        std::abort();
    }

    GraphicsPipelineDesc desc;
    desc.vertex_shader = &vs;
    desc.fragment_shader = &fs;
    desc.vertex_layout = scene_vertex_layout();
    desc.set_layouts = {state.scene_set_layout, state.scene_ubo_layout, state.scene_object_layout, state.lights_layout};
    desc.color_formats = {};
    desc.depth_format = state.depth_format;
    desc.samples = state.samples;
    desc.depth_test = true;
    desc.depth_write = true;
    pipeline_ = Pipeline::create(ctx, desc);
}

void ForwardDepthPass::destroy(Context& ctx) { pipeline_.destroy(ctx.device()); }

void ForwardDepthPass::declare(ResourceBuilder& b, RenderState& state)
{
    if (state.render_path != RenderPath::Forward)
    {
        return;
    }
    Frame& frame = *state.frame;
    const bool multisampled = state.samples > 1;
    depth_handle_ = b.add_image(
        "sceneDepth",
        {state.depth_format, state.extent,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         state.samples},
        ResourceUsage::DepthWrite);
    if (multisampled)
    {
        depth_resolve_handle_ = b.add_image(
            "sceneDepthResolve",
            {state.depth_format, state.extent,
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
             VK_SAMPLE_COUNT_1_BIT},
            ResourceUsage::DepthWrite);
    }
    b.read_image(pass_output(state, OutputSlot::ShadowMap), ResourceUsage::DepthRead);
    b.read_buffer(frame.indirect_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.draw_count_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.object_buffer, BufferUsage::StorageRead);

    // The screen-space occlusion and the temporal pass read the *single-sample* depth, which
    // is why the resolved one is what gets published when the frame is multisampled, while
    // the colour pass tests against the multisampled attachment it was rasterized with.
    pass_output(state, OutputSlot::SceneDepth) = multisampled ? depth_resolve_handle_ : depth_handle_;
    pass_output(state, OutputSlot::SceneDepthAttachment) = depth_handle_;
}

void ForwardDepthPass::record(RecordContext& ctx, RenderState& state)
{
    if (state.render_path != RenderPath::Forward)
    {
        return;
    }
    VkClearValue clear_depth;
    clear_depth.depthStencil = {1.0f, 0u};
    VkRenderingAttachmentInfo depth_att =
        rendering_attachment(ctx.image_view(depth_handle_), ctx.layout(depth_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                             VK_ATTACHMENT_STORE_OP_STORE, clear_depth);
    if (depth_resolve_handle_ != kInvalidHandle)
    {
        // The first sample, not the average: an averaged depth is not the depth of any
        // surface, and every consumer of this image treats it as one.
        depth_att.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        depth_att.resolveImageView = ctx.image_view(depth_resolve_handle_);
        depth_att.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    }
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(depth_handle_), nullptr, 0, &depth_att);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(depth_handle_));

    Frame& frame = *state.frame;
    const VkDescriptorSet sets[4] = {state.scene_set, frame.ubo_set, frame.object_set, state.lights_set};
    draw_opaque_list(ctx, state, pipeline_, sets, 4);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// ForwardColorPass
// ---------------------------------------------------------------------------

void ForwardColorPass::create(Context& ctx, RenderState& state)
{
    if (state.render_path != RenderPath::Forward)
    {
        return;
    }
    ctx_ = &ctx;
    auto vs = compile_glsl(load_shader_file("geometry.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "geometry.vert.glsl");
    auto fs = compile_glsl(load_shader_file("scene.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "scene.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile the forward colour shaders");
        std::abort();
    }

    ao_set_.create(ctx.device());

    GraphicsPipelineDesc desc;
    desc.vertex_shader = &vs;
    desc.fragment_shader = &fs;
    desc.vertex_layout = scene_vertex_layout();
    desc.set_layouts = {state.scene_set_layout, state.scene_ubo_layout, state.scene_object_layout, state.lights_layout,
                        ao_set_.layout};
    desc.color_formats = {state.color_format, state.velocity_format};
    desc.depth_format = state.depth_format;
    desc.samples = state.samples;
    // Test, do not write: the depth prepass already decided which surface is nearest, and a
    // second writer would only produce the same values -- or different ones, where the two passes
    // disagree about the alpha test.
    //
    // The comparison is less-*or-equal*, not less. The depth being tested against is this
    // surface's own, written by the prepass from the same vertices and the same matrices, so it
    // compares equal -- and a strict less would reject every fragment of every object. That is
    // what it did: the whole opaque scene disappeared and only the sky and the ground, which
    // covers the depth range itself, were left.
    desc.depth_test = true;
    desc.depth_write = false;
    desc.depth_compare = VK_COMPARE_OP_LESS_OR_EQUAL;
    pipeline_ = Pipeline::create(ctx, desc);
}

void ForwardColorPass::destroy(Context& ctx)
{
    pipeline_.destroy(ctx.device());
    ao_set_.destroy(ctx.device());
}

void ForwardColorPass::declare(ResourceBuilder& b, RenderState& state)
{
    if (state.render_path != RenderPath::Forward)
    {
        return;
    }
    Frame& frame = *state.frame;
    // Captured here rather than read back at record time: the transparent pass republishes the
    // colour slot with the resolved image, and every pass declares before any pass records.
    color_handle_ = pass_output(state, OutputSlot::SceneColor);
    velocity_handle_ = pass_output(state, OutputSlot::SceneVelocity);
    depth_handle_ = pass_output(state, OutputSlot::SceneDepthAttachment);
    // Load, not clear: the backdrop is already in both targets, and the geometry writes over
    // exactly the pixels it covers.
    b.write_image(color_handle_, ResourceUsage::ColorLoadWrite);
    b.write_image(velocity_handle_, ResourceUsage::ColorLoadWrite);
    b.read_image(depth_handle_, ResourceUsage::DepthTestRead);
    b.read_image(pass_output(state, OutputSlot::ShadowMap), ResourceUsage::DepthRead);
    b.read_image(pass_output(state, OutputSlot::Ao), ResourceUsage::ShaderRead);
    b.read_buffer(frame.indirect_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.draw_count_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.object_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.tile_list_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.tile_grid_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.lights_buffer, BufferUsage::StorageRead);
}

void ForwardColorPass::record(RecordContext& ctx, RenderState& state)
{
    if (state.render_path != RenderPath::Forward)
    {
        return;
    }
    Frame& frame = *state.frame;
    const ResourceHandle color = color_handle_;
    const ResourceHandle velocity = velocity_handle_;
    const ResourceHandle depth = depth_handle_;

    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(color), ctx.layout(color), VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_STORE, VkClearValue{});
    VkRenderingAttachmentInfo velocity_att =
        rendering_attachment(ctx.image_view(velocity), ctx.layout(velocity), VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_STORE, VkClearValue{});
    VkRenderingAttachmentInfo depth_att =
        rendering_attachment(ctx.image_view(depth), ctx.layout(depth), VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_STORE, VkClearValue{});
    VkRenderingAttachmentInfo attachments[2] = {color_att, velocity_att};
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(color), attachments, 2, &depth_att);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(color));

    // The AO factor reachable from this frame's slot; the set is rewritten only when the
    // transient image it points at moves.
    const ResourceHandle ao = pass_output(state, OutputSlot::Ao);
    VkDescriptorImageInfo ao_info{state.linear_sampler, ctx.image_view(ao), ctx.layout(ao)};
    update_set_if_changed(ctx_->device(), ao_set_.sets[state.frame_index], &ao_info, 1,
                          cached_views_[state.frame_index].data(), cached_layouts_[state.frame_index].data());

    const VkDescriptorSet sets[5] = {state.scene_set, frame.ubo_set, frame.object_set, state.lights_set,
                                     ao_set_.sets[state.frame_index]};
    draw_opaque_list(ctx, state, pipeline_, sets, 5);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// TransparentPass
// ---------------------------------------------------------------------------

void TransparentPass::create(Context& ctx, RenderState& state)
{
    ctx_ = &ctx;
    auto vs = compile_glsl(load_shader_file("geometry.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "geometry.vert.glsl");
    auto fs =
        compile_glsl(load_shader_file("transparent.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "transparent.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile the transparent shaders");
        std::abort();
    }

    ao_set_.create(ctx.device());

    GraphicsPipelineDesc desc;
    desc.vertex_shader = &vs;
    desc.fragment_shader = &fs;
    desc.vertex_layout = scene_vertex_layout();
    desc.set_layouts = {state.scene_set_layout, state.scene_ubo_layout, state.scene_object_layout, state.lights_layout,
                        ao_set_.layout};
    // Two attachments, but only the colour one is written. The motion-vector target is bound
    // so that its multisampled contents are resolved at the end of this pass -- it is the last
    // writer of both -- while the mask keeps a blended draw out of it: the vectors belong to
    // the opaque surface, and adding a partly-transparent one would record the motion of a
    // surface the pixel only partly shows.
    desc.color_formats = {state.color_format, state.velocity_format};
    desc.depth_format = state.depth_format;
    desc.samples = state.samples;
    desc.depth_test = true;
    desc.depth_write = false;
    // Equal passes: the surface this fragment belongs to is the one the opaque depth already
    // holds, and a blended draw must land on it rather than be rejected for matching it.
    desc.depth_compare = VK_COMPARE_OP_LESS_OR_EQUAL;
    desc.cull_mode = VK_CULL_MODE_NONE;
    desc.color_states = {ColorAttachmentState::alpha_blend(), ColorAttachmentState::untouched()};
    pipeline_ = Pipeline::create(ctx, desc);
}

void TransparentPass::destroy(Context& ctx)
{
    pipeline_.destroy(ctx.device());
    ao_set_.destroy(ctx.device());
}

void TransparentPass::declare(ResourceBuilder& b, RenderState& state)
{
    Frame& frame = *state.frame;
    color_target_ = pass_output(state, OutputSlot::SceneColor);
    velocity_target_ = pass_output(state, OutputSlot::SceneVelocity);
    depth_handle_ = pass_output(state, OutputSlot::SceneDepthAttachment);

    b.write_image(color_target_, ResourceUsage::ColorLoadWrite);
    b.write_image(velocity_target_, ResourceUsage::ColorLoadWrite);
    // Read, never write: the transparent geometry is composited *against* the opaque depth,
    // and writing it would both corrupt that depth and invalidate the Hi-Z pyramid built from
    // it for the next frame's culling.
    b.read_image(depth_handle_, ResourceUsage::DepthTestRead);
    b.read_image(pass_output(state, OutputSlot::ShadowMap), ResourceUsage::DepthRead);
    b.read_image(pass_output(state, OutputSlot::Ao), ResourceUsage::ShaderRead);
    b.read_buffer(frame.transparent_indirect_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.object_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.tile_list_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.tile_grid_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.lights_buffer, BufferUsage::StorageRead);

    // This pass performs the multisampled resolve, so what the temporal pass reads is the
    // single-sample image rather than the attachment.
    color_resolve_ = pass_output(state, OutputSlot::SceneColorResolve);
    velocity_resolve_ = pass_output(state, OutputSlot::SceneVelocityResolve);
    if (color_resolve_ != kInvalidHandle)
    {
        pass_output(state, OutputSlot::SceneColor) = color_resolve_;
        pass_output(state, OutputSlot::SceneVelocity) = velocity_resolve_;
    }
}

void TransparentPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    const bool multisampled = color_resolve_ != kInvalidHandle;

    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(color_target_), ctx.layout(color_target_), VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_STORE, VkClearValue{});
    VkRenderingAttachmentInfo velocity_att =
        rendering_attachment(ctx.image_view(velocity_target_), ctx.layout(velocity_target_), VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_STORE, VkClearValue{});
    if (multisampled)
    {
        // Resolving here rather than in a pass of its own: this is the last writer of both
        // attachments, so one rendering scope can resolve them without a second full-screen
        // pass over two images that are already complete.
        color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        color_att.resolveImageView = ctx.image_view(color_resolve_);
        color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        velocity_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        velocity_att.resolveImageView = ctx.image_view(velocity_resolve_);
        velocity_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    VkRenderingAttachmentInfo depth_att =
        rendering_attachment(ctx.image_view(depth_handle_), ctx.layout(depth_handle_), VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_STORE, VkClearValue{});
    VkRenderingAttachmentInfo attachments[2] = {color_att, velocity_att};
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(color_target_), attachments, 2, &depth_att);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(color_target_));

    if (frame.transparent_count > 0)
    {
        const ResourceHandle ao = pass_output(state, OutputSlot::Ao);
        VkDescriptorImageInfo ao_info{state.linear_sampler, ctx.image_view(ao), ctx.layout(ao)};
        update_set_if_changed(ctx_->device(), ao_set_.sets[state.frame_index], &ao_info, 1,
                              cached_views_[state.frame_index].data(), cached_layouts_[state.frame_index].data());

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
        const VkDescriptorSet sets[5] = {state.scene_set, frame.ubo_set, frame.object_set, state.lights_set,
                                         ao_set_.sets[state.frame_index]};
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 5, sets, 0, nullptr);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &state.geometry_vertex_buffer, &zero);
        vkCmdBindIndexBuffer(ctx.cmd(), state.geometry_index_buffer, 0, VK_INDEX_TYPE_UINT32);
        const uint32_t count_offset =
            state.object_capacity * static_cast<uint32_t>(sizeof(VkDrawIndexedIndirectCommand));
        vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.transparent_indirect_buffer, 0,
                                      frame.transparent_indirect_buffer, count_offset, state.object_capacity,
                                      sizeof(VkDrawIndexedIndirectCommand));
    }
    vkCmdEndRendering(ctx.cmd());
}

} // namespace vkengine
