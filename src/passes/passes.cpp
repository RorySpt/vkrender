#include "passes/passes.hpp"

#include "core/env.hpp"
#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <imgui.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cstdlib>
#include <array>

namespace vkengine
{

namespace
{

    // Inserts a single color image layout transition. Used by passes that run
    // several internal stages (SSAO blur, bloom chain); the render graph only
    // synchronizes between passes.
    void transition_color_image(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout, VkImageLayout new_layout,
                                VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
    {
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = src_stage;
        barrier.srcAccessMask = src_access;
        barrier.dstStageMask = dst_stage;
        barrier.dstAccessMask = dst_access;
        barrier.oldLayout = old_layout;
        barrier.newLayout = new_layout;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Skips the descriptor write when the bound image views/layouts are
    // unchanged since the last frame (transient pool views are stable once the
    // pool is warm). cached_views/cached_layouts must hold at least `count`
    // entries.
    void update_set_if_changed(VkDevice device, VkDescriptorSet set, const VkDescriptorImageInfo* infos, uint32_t count,
                               VkImageView* cached_views, VkImageLayout* cached_layouts)
    {
        bool changed = false;
        for (uint32_t i = 0; i < count; ++i)
        {
            if (cached_views[i] != infos[i].imageView || cached_layouts[i] != infos[i].imageLayout)
            {
                cached_views[i] = infos[i].imageView;
                cached_layouts[i] = infos[i].imageLayout;
                changed = true;
            }
        }
        if (!changed)
            return;
        std::vector<VkWriteDescriptorSet> writes(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, count, writes.data(), 0, nullptr);
    }

    // Records a fullscreen triangle pass drawing into one color attachment.
    void draw_fullscreen(VkCommandBuffer cmd, const Pipeline& pipeline, VkDescriptorSet set, VkImageView target_view,
                         VkImageLayout target_layout, VkExtent2D target_extent, const glm::vec4* push_constant)
    {
        VkClearValue clear_color;
        clear_color.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingAttachmentInfo color_att = rendering_attachment(
            target_view, target_layout, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clear_color);
        VkRenderingInfo rendering_info = rendering_ci(target_extent, &color_att, 1, nullptr);
        vkCmdBeginRendering(cmd, &rendering_info);
        set_viewport_and_scissor(cmd, target_extent);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.pipeline());
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.layout(), 0, 1, &set, 0, nullptr);
        if (push_constant)
        {
            vkCmdPushConstants(cmd, pipeline.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(glm::vec4),
                               push_constant);
        }
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

} // namespace

// ---------------------------------------------------------------------------
// CullPass
// ---------------------------------------------------------------------------

void CullPass::create(Context& ctx, RenderState& state)
{
    ctx_ = &ctx;

    auto cs = compile_glsl(load_shader_file("cull.comp.glsl"), VK_SHADER_STAGE_COMPUTE_BIT, "cull.comp.glsl");
    if (cs.empty())
    {
        spdlog::critical("Failed to compile cull shader");
        std::abort();
    }

    // Set 1 holds the two per-frame resources this pass reads besides the geometry data:
    // the previous frame's depth copy (the centre-point estimate) and the occlusion
    // decisions the previous frame made. One is an external image whose view and layout the
    // graph resolves, the other a buffer the graph does not track a producer for -- it was
    // written by an earlier submission, which is what "decided last frame" means, and the
    // barrier for that is one this pass records itself.
    VkDescriptorSetLayoutBinding depth_bindings[2] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
    };
    VkDescriptorSetLayoutCreateInfo depth_layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    depth_layout_ci.bindingCount = 2;
    depth_layout_ci.pBindings = depth_bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &depth_layout_ci, nullptr, &depth_layout_));

    // One set per frame in flight: a set that a submitted command buffer may still be
    // executing must not be rewritten, and frames sharing a slot are serialized by the
    // slot's fence.
    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight},
    };
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pool_ci, nullptr, &depth_pool_));
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = depth_pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &depth_layout_;
    for (VkDescriptorSet& set : depth_sets_)
    {
        VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc, &set));
    }

    // Nearest, and clamped at the top: the depth sample is one exact pixel -- the instance
    // centre. maxLod 1.0 (the value the single-mip samplers here use) would be wrong for a
    // pyramid, which is why this sampler never sees one any more: the pyramid is sampled by
    // the decision pass, whose sampler is created with VK_LOD_CLAMP_NONE.
    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VK_CHECK(vkCreateSampler(ctx.device(), &sampler_info, nullptr, &depth_sampler_));

    // The frustum planes and the view-projection are per *view* and arrive through
    // binding 8 of the object set, so the descriptor sets here are the per-frame
    // geometry data and the depth copy.
    VkPushConstantRange push_constant{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CullPC)};
    pipeline_ = Pipeline::create_compute(ctx, cs, {state.scene_object_layout, depth_layout_}, &push_constant, 1);
}

void CullPass::destroy(Context& ctx)
{
    pipeline_.destroy(ctx.device());
    VkDevice device = ctx.device();
    if (depth_sampler_)
    {
        vkDestroySampler(device, depth_sampler_, nullptr);
        depth_sampler_ = VK_NULL_HANDLE;
    }
    if (depth_pool_)
    {
        vkDestroyDescriptorPool(device, depth_pool_, nullptr);
        depth_pool_ = VK_NULL_HANDLE;
        depth_sets_ = {};
    }
    if (depth_layout_)
    {
        vkDestroyDescriptorSetLayout(device, depth_layout_, nullptr);
        depth_layout_ = VK_NULL_HANDLE;
    }
}

void CullPass::declare(ResourceBuilder& b, RenderState& state)
{
    Frame& frame = *state.frame;
    // The draw counts are reset with vkCmdFillBuffer before each dispatch; that
    // transfer -> compute transition is inserted by this pass itself, so only the
    // final states are declared here.
    b.write_buffer(frame.draw_count_buffer, BufferUsage::StorageWrite);
    b.write_buffer(frame.indirect_buffer, BufferUsage::StorageWrite);
    for (uint32_t view = 0; view < state.cull_view_count; ++view)
    {
        if (state.cull_views[view].count != VK_NULL_HANDLE)
            b.write_buffer(state.cull_views[view].count, BufferUsage::StorageWrite);
        if (state.cull_views[view].indirect != VK_NULL_HANDLE)
            b.write_buffer(state.cull_views[view].indirect, BufferUsage::StorageWrite);
    }
    b.read_buffer(frame.object_buffer, BufferUsage::StorageRead);
    // The per-view cull data is filled by this pass from RenderState and read by its own
    // dispatch, so declaring the write is what orders the host write against it.
    b.write_buffer(frame.cull_view_buffer, BufferUsage::StorageWrite);

    // The depth copy is declared here rather than in the pass that writes it because the
    // graph tracks a resource's layout from its first use in the frame, and this pass is
    // that first use: the copy is entered in COLOR_ATTACHMENT, where the previous frame
    // with this slot left it (the depth copy pass writes it as a color attachment). The
    // write side reuses this handle through OutputSlot::DepthCopy. The usage list is the
    // renderer's own, copy for copy, down to the TRANSFER_DST the creation-time clear needs
    // and the TRANSFER_SRC --dump-depth copies it out with: a descriptor that disagrees with
    // the image it names is the kind of mismatch that only surfaces later, as a validation
    // error somewhere else.
    ImageDesc desc{VK_FORMAT_R32_SFLOAT, state.extent,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_SAMPLE_COUNT_1_BIT};
    ResourceHandle depth_copy =
        b.add_external_image("depthCopy", state.depth_copy_image, state.depth_copy_view, desc,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, ResourceUsage::ShaderRead);
    pass_output(state, OutputSlot::DepthCopy) = depth_copy;

    // The Hi-Z pyramid, declared here for the same reason: this pass is its first user in
    // the frame. It enters in SHADER_READ_ONLY, where the previous frame with this slot
    // left it (read by the decision pass at the end of that frame), and the build pass
    // later transitions it to the general layout for its storage writes.
    ImageDesc hiz_desc{VK_FORMAT_R32_SFLOAT,
                       {hiz_level_dimension(state.extent.width, 0), hiz_level_dimension(state.extent.height, 0)},
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       VK_SAMPLE_COUNT_1_BIT};
    hiz_desc.mips = state.hiz_levels;
    state.hiz_handle = b.add_external_image("hiz", state.hiz_image, state.hiz_view, hiz_desc,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ResourceUsage::ShaderRead);

    // The cascades' pyramids, same contract: entered in the read layout the decision pass
    // left them in, written later in the frame by the build pass from the shadow map this
    // frame renders. Declared for every cascade the frame has, so the graph's view of the
    // frame does not depend on whether the decisions are switched on -- only on the cascade
    // count, which the shadow pass also fixes.
    for (ResourceHandle& handle : state.hiz_cascade_handles)
    {
        handle = kInvalidHandle; // cleared first: a slot that is not filled must not keep last frame's handle
    }
    for (uint32_t cascade = 0; cascade < state.shadow_cascade_count && cascade < kVkShadowCascades; ++cascade)
    {
        if (state.hiz_cascade_images[cascade] == VK_NULL_HANDLE || state.hiz_cascade_levels == 0)
        {
            continue;
        }
        ImageDesc cascade_desc{
            VK_FORMAT_R32_SFLOAT,
            {hiz_level_dimension(state.shadow_map_size, 0), hiz_level_dimension(state.shadow_map_size, 0)},
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_SAMPLE_COUNT_1_BIT};
        cascade_desc.mips = state.hiz_cascade_levels;
        state.hiz_cascade_handles[cascade] = b.add_external_image(
            fmt::format("hizCascade{}", cascade), state.hiz_cascade_images[cascade], state.hiz_cascade_views[cascade],
            cascade_desc, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ResourceUsage::ShaderRead);
    }

    // The decisions this pass reads were written by an earlier submission, not by a pass in
    // this frame, so the graph has no producer to derive a barrier from -- it only knows the
    // buffer is read here. Declaring the read is still what puts the resource in the graph's
    // dump with the right name; the synchronization is recorded in record().
    if (state.hiz_decision_buffer != VK_NULL_HANDLE)
    {
        b.read_buffer(state.hiz_decision_buffer, BufferUsage::StorageRead);
    }
}

void CullPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    VkCommandBuffer cmd = ctx.cmd();
    const uint32_t groups = (state.object_count + kWorkgroup - 1) / kWorkgroup;

    // Read once per frame rather than once per view: these are diagnostics and switches,
    // and re-reading the environment inside the view loop would repeat the same lookup
    // four times.
    const bool no_chunk_cull = env_enabled("VKENGINE_NO_CHUNK_CULL");
    const bool collect_stats = env_enabled("VKENGINE_CULL_STATS");
    // Diagnostic: allocate every instance's draw command at its own slot and let the draw
    // count say how many slots to read, instead of handing slots out with an atomic counter.
    // The frame becomes reproducible (see the README on why it was not), at the cost of the
    // draw issuing one command per instance instead of one per visible instance.
    const bool deterministic = env_enabled("VKENGINE_DETERMINISTIC_ORDER");

    // Upload the per-view cull data. The planes and the matrices change whenever the
    // camera does, so this is per frame; the pass fills what it consumes rather than
    // asking the renderer to.
    if (frame.cull_view_mapped != nullptr)
    {
        auto* views = static_cast<CullViewData*>(frame.cull_view_mapped);
        const uint32_t count = std::min(state.cull_view_count, frame.cull_view_capacity);
        for (uint32_t view = 0; view < count; ++view)
        {
            for (uint32_t plane = 0; plane < 6; ++plane)
            {
                views[view].planes[plane] = state.cull_views[view].planes[plane];
            }
            views[view].view_proj = state.cull_views[view].view_proj;
            // The projection is a separate field, and the decision pass reads its Z
            // coefficients: leaving it unwritten makes every distance come out as zero,
            // which reads as "everything is occluded".
            views[view].proj = state.cull_views[view].proj;
            views[view].viewport = state.cull_views[view].viewport;
        }
    }

    // Point the two bindings at this frame's resources: the depth copy in the layout the
    // graph just transitioned it to, and the decisions the previous frame left for this one.
    const ResourceHandle depth_copy = pass_output(state, OutputSlot::DepthCopy);
    VkDescriptorSet slot_set = depth_sets_[state.frame_index];
    VkDescriptorBufferInfo decision_info{state.hiz_decision_buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo depth_info{depth_sampler_, ctx.image_view(depth_copy), ctx.layout(depth_copy)};
    if (cached_depth_views_[state.frame_index] != depth_info.imageView ||
        cached_depth_layouts_[state.frame_index] != depth_info.imageLayout ||
        cached_decision_buffers_[state.frame_index] != state.hiz_decision_buffer)
    {
        cached_depth_views_[state.frame_index] = depth_info.imageView;
        cached_depth_layouts_[state.frame_index] = depth_info.imageLayout;
        cached_decision_buffers_[state.frame_index] = state.hiz_decision_buffer;
        VkWriteDescriptorSet writes[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot_set, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_info, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot_set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             nullptr, &decision_info, nullptr},
        };
        vkUpdateDescriptorSets(ctx_->device(), 2, writes, 0, nullptr);
    }

    // Order this frame's reads of the decisions after the submission that wrote them.
    //
    // The graph cannot do it: the producer is a pass in an *earlier* frame, and the slot
    // fence that covers every other cross-frame resource here does not apply -- that fence
    // was signalled by the frame three slots back, while the decision buffer this pass reads
    // was written by the immediately preceding frame, which may still be executing. What
    // makes it correct is queue submission order: this command buffer is submitted after
    // that one on the same queue, and a pipeline barrier's first scope includes every
    // command submitted before it. The renderer's loop submits one frame per submit and in
    // order, so the dependency is real; a future second queue or an out-of-order submit
    // would have to make this explicit instead.
    if (state.hiz_decision_buffer != VK_NULL_HANDLE)
    {
        VkBufferMemoryBarrier2 decision_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        decision_barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        decision_barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        decision_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        decision_barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        decision_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        decision_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        decision_barrier.buffer = state.hiz_decision_buffer;
        decision_barrier.offset = 0;
        decision_barrier.size = VK_WHOLE_SIZE;
        VkDependencyInfo decision_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        decision_dep.bufferMemoryBarrierCount = 1;
        decision_dep.pBufferMemoryBarriers = &decision_barrier;
        vkCmdPipelineBarrier2(cmd, &decision_dep);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.pipeline());

    for (uint32_t view = 0; view < state.cull_view_count; ++view)
    {
        const CullView& cull = state.cull_views[view];
        if (cull.count == VK_NULL_HANDLE || cull.indirect == VK_NULL_HANDLE)
            continue;
        VkDescriptorSet sets[2] = {frame.object_set, slot_set};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.layout(), 0, 2, sets, 0, nullptr);

        // Reset this view's draw count before accumulating into it -- except in
        // deterministic mode, where nothing accumulates into it: the count is the number of
        // slots the draw should read, which is every instance, and empty commands for the
        // rejected ones are already in place.
        vkCmdFillBuffer(cmd, cull.count, 0, sizeof(uint32_t), deterministic ? state.object_count : 0u);
        VkBufferMemoryBarrier2 reset_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        reset_barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        reset_barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        reset_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        reset_barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        reset_barrier.buffer = cull.count;
        reset_barrier.offset = 0;
        reset_barrier.size = VK_WHOLE_SIZE;
        VkDependencyInfo reset_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        reset_dep.bufferMemoryBarrierCount = 1;
        reset_dep.pBufferMemoryBarriers = &reset_barrier;
        vkCmdPipelineBarrier2(cmd, &reset_dep);

        CullPC pc{};
        pc.camera_pos = glm::vec4(state.camera->eye(), 1.0f);
        // Only the camera view may substitute a lower-detail mesh: the shadow
        // cascades must always rasterize the full-resolution geometry.
        pc.use_lod = (view == kVkCameraCullView) ? 1 : 0;
        // Debug override: VKENGINE_LOD_THRESHOLD lets a run force the reduced mesh
        // everywhere (e.g. 99) or disable it entirely (0), without rebuilding.
        // Handy for judging LOD quality and for bisecting a suspected LOD artifact.
        pc.lod_threshold = env_float("VKENGINE_LOD_THRESHOLD", pc.lod_threshold);
        pc.view_index = static_cast<int32_t>(view);
        // The coarse level runs for every view. It cannot reject something the object
        // test would have kept -- a cell's bounds enclose its members -- and
        // VKENGINE_NO_CHUNK_CULL turns it off so that claim can be checked by comparing
        // the resulting draw counts.
        pc.use_chunk_cull = no_chunk_cull ? 0 : 1;
        // Every view has decisions of its own, made against a depth buffer of that view: the
        // camera's from its depth copy, each cascade's from that cascade's shadow map layer,
        // which the light rendered. The cascade decision answers a different question -- what
        // the light cannot reach -- and a caster that is hidden from the light is one whose
        // absence cannot change the shadow map.
        //
        // 2 = count without applying: the instances are still drawn, so the decisions can be
        // measured apart from their consequences.
        const bool view_hiz = view == kVkCameraCullView
            ? state.hiz_enabled
            : (state.hiz_cascades_enabled && state.hiz_cascade_handles[view - 1] != kInvalidHandle);
        pc.use_hiz = view_hiz ? (env_enabled("VKENGINE_HIZ_COUNT_ONLY") ? 2 : 1) : 0;
        // Diagnostic: apply decisions even to instances that moved since they were made,
        // which is what this design refuses to do by default. It exists to measure what the
        // guard buys (see docs/scene_architecture.md stage 7).
        if (env_enabled("VKENGINE_HIZ_IGNORE_MOTION"))
        {
            pc.use_hiz = view_hiz ? 3 : 0;
        }
        // Every view keeps its own block of counters: the funnel is per view (the cascades
        // cover different regions by construction, so adding their numbers to the camera's
        // would mean nothing), and the printout names the view each block belongs to.
        pc.collect_stats = collect_stats ? 1 : 0;
        pc.count_hiz = (pc.use_hiz != 0) ? 1 : 0;
        pc.stats_base = view * kCullStatCount;
        pc.deterministic = deterministic ? 1 : 0;
        pc.object_count = state.object_count;
        if (pc.collect_stats != 0)
        {
            // Zero this view's counters before accumulating into them. Only its own block:
            // the views are dispatched in sequence, and clearing the whole buffer here would
            // erase the view before this one. The decision pass runs later in the frame and
            // only writes [7], which is zeroed here like the rest.
            vkCmdFillBuffer(cmd, frame.cull_stats_buffer, pc.stats_base * sizeof(uint32_t),
                            kCullStatCount * sizeof(uint32_t), 0);
            VkBufferMemoryBarrier2 stats_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            stats_barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            stats_barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            stats_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            stats_barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            stats_barrier.buffer = frame.cull_stats_buffer;
            stats_barrier.offset = pc.stats_base * sizeof(uint32_t);
            stats_barrier.size = kCullStatCount * sizeof(uint32_t);
            VkDependencyInfo stats_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            stats_dep.bufferMemoryBarrierCount = 1;
            stats_dep.pBufferMemoryBarriers = &stats_barrier;
            vkCmdPipelineBarrier2(cmd, &stats_dep);
        }
        vkCmdPushConstants(cmd, pipeline_.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

        if (groups > 0)
            vkCmdDispatch(cmd, groups, 1, 1);
    }
}

// ---------------------------------------------------------------------------
// DepthCopyPass
// ---------------------------------------------------------------------------

void DepthCopyPass::create(Context& ctx, RenderState&)
{
    ctx_ = &ctx;

    VkDescriptorSetLayoutBinding depth_binding =
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 1;
    layout_ci.pBindings = &depth_binding;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &layout_ci, nullptr, &layout_));

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pool_ci, nullptr, &pool_));
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &layout_;
    for (VkDescriptorSet& set : sets_)
    {
        VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc, &set));
    }

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    VK_CHECK(vkCreateSampler(ctx.device(), &sampler_info, nullptr, &sampler_));

    auto vs = compile_glsl(load_shader_file("taa.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "taa.vert.glsl");
    auto fs =
        compile_glsl(load_shader_file("depth_copy.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "depth_copy.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile depth copy shaders");
        std::abort();
    }
    // The destination is a colour image holding one float per pixel, so the pipeline's
    // colour format is R32_SFLOAT rather than the depth format. No depth attachment: this
    // is a copy, not a render.
    pipeline_ = Pipeline::create(ctx, vs, fs, VertexLayout{}, {layout_}, nullptr, 0, {VK_FORMAT_R32_SFLOAT},
                                 VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT, 0.0f, 0.0f, /*depthTest=*/false,
                                 /*blend=*/false);
}

void DepthCopyPass::destroy(Context& ctx)
{
    pipeline_.destroy(ctx.device());
    if (sampler_)
    {
        vkDestroySampler(ctx.device(), sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
    }
    if (pool_)
    {
        vkDestroyDescriptorPool(ctx.device(), pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
        sets_ = {};
    }
    if (layout_)
    {
        vkDestroyDescriptorSetLayout(ctx.device(), layout_, nullptr);
        layout_ = VK_NULL_HANDLE;
    }
}

void DepthCopyPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.read_image(pass_output(state, OutputSlot::SceneDepth), ResourceUsage::DepthRead);
    // The destination is this frame's persistent copy, whose handle (and therefore whose
    // tracked layout) the cull pass created earlier in the frame: it entered the frame in
    // COLOR_ATTACHMENT and was read as a shader resource, so this write transitions it
    // back. Declaring the same resource from two passes is what lets the graph see the
    // read-then-write within the frame instead of the two looking like separate images.
    b.write_image(pass_output(state, OutputSlot::DepthCopy), ResourceUsage::ColorWrite);
}

void DepthCopyPass::record(RecordContext& ctx, RenderState& state)
{
    const ResourceHandle destination = pass_output(state, OutputSlot::DepthCopy);
    VkDescriptorSet set = sets_[state.frame_index];
    VkDescriptorImageInfo depth_info{sampler_, ctx.image_view(pass_output(state, OutputSlot::SceneDepth)),
                                     ctx.layout(pass_output(state, OutputSlot::SceneDepth))};
    update_set_if_changed(ctx_->device(), set, &depth_info, 1, &cached_views_[state.frame_index],
                          &cached_layouts_[state.frame_index]);

    VkClearValue clear{};
    VkRenderingAttachmentInfo color_att =
        rendering_attachment(ctx.image_view(destination), ctx.layout(destination), VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                             VK_ATTACHMENT_STORE_OP_STORE, clear);
    VkRenderingInfo rendering_info = rendering_ci(ctx.extent(destination), &color_att, 1, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    set_viewport_and_scissor(ctx.cmd(), ctx.extent(destination));
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1, &set, 0, nullptr);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// HiZBuildPass
// ---------------------------------------------------------------------------

namespace
{

    // A compute barrier over one image, used between the Hi-Z levels. The graph only
    // synchronizes between passes, and building a level while reading its parent is a
    // hazard inside one pass.
    void hiz_level_barrier(VkCommandBuffer cmd, VkImage image, uint32_t level)
    {
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace

void HiZBuildPass::create(Context& ctx, RenderState&)
{
    ctx_ = &ctx;
    auto cs = compile_glsl(load_shader_file("hiz_build.comp.glsl"), VK_SHADER_STAGE_COMPUTE_BIT, "hiz_build.comp.glsl");
    if (cs.empty())
    {
        spdlog::critical("Failed to compile Hi-Z build shader");
        std::abort();
    }

    // binding 0: the resolved depth this frame; binding 1: the chain being built (read);
    // binding 2: one storage view per level, so imageStore can name the level it writes.
    VkDescriptorSetLayoutBinding bindings[3] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        desc_set_layout_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT, kMaxHiZLevels),
    };
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 3;
    layout_ci.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &layout_ci, nullptr, &layout_));

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * kSourceCount * 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxFramesInFlight * kSourceCount * kMaxHiZLevels},
    };
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight * kSourceCount;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pool_ci, nullptr, &pool_));

    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &layout_;
    for (std::array<VkDescriptorSet, kSourceCount>& slot_sets : sets_)
    {
        for (VkDescriptorSet& set : slot_sets)
        {
            VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc, &set));
        }
    }

    // Nearest and clamped: every read is a texel fetch by index, never a filtered sample.
    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VK_CHECK(vkCreateSampler(ctx.device(), &sampler_info, nullptr, &depth_sampler_));

    VkPushConstantRange push_constant{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(HiZBuildPC)};
    pipeline_ = Pipeline::create_compute(ctx, cs, {layout_}, &push_constant, 1);
}

void HiZBuildPass::destroy(Context& ctx)
{
    pipeline_.destroy(ctx.device());
    if (depth_sampler_)
    {
        vkDestroySampler(ctx.device(), depth_sampler_, nullptr);
        depth_sampler_ = VK_NULL_HANDLE;
    }
    if (pool_)
    {
        vkDestroyDescriptorPool(ctx.device(), pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
        sets_ = {};
    }
    if (layout_)
    {
        vkDestroyDescriptorSetLayout(ctx.device(), layout_, nullptr);
        layout_ = VK_NULL_HANDLE;
    }
}

void HiZBuildPass::declare(ResourceBuilder& b, RenderState& state)
{
    // The scene pass's resolved depth, read the same way SSAO and TAA read it.
    b.read_image(pass_output(state, OutputSlot::SceneDepth), ResourceUsage::DepthRead);
    // The pyramid enters the frame in the layout the previous frame with this slot left it
    // in (a read by the validation pass), and this pass writes it as a storage image,
    // which the graph maps to the general layout.
    b.write_image(state.hiz_handle, ResourceUsage::ShaderWrite, {0, state.hiz_levels, 0, 1});

    // The cascades' sources: the shadow map this frame rendered. It is entered in
    // UNDEFINED by the shadow pass (every layer is cleared before it is drawn), so reading
    // it here needs the read-only depth layout the scene pass already takes it to, and the
    // graph inserts the barrier because this pass comes after the shadow pass.
    const bool cascades = state.hiz_cascade_levels > 0 && state.shadow_cascade_count > 0;
    if (cascades && pass_output(state, OutputSlot::ShadowMap) != kInvalidHandle)
    {
        b.read_image(pass_output(state, OutputSlot::ShadowMap), ResourceUsage::DepthRead);
    }
    for (uint32_t cascade = 0; cascade < state.shadow_cascade_count && cascade < kVkShadowCascades; ++cascade)
    {
        if (state.hiz_cascade_handles[cascade] != kInvalidHandle)
        {
            b.write_image(state.hiz_cascade_handles[cascade], ResourceUsage::ShaderWrite,
                          {0, state.hiz_cascade_levels, 0, 1});
        }
    }
}

void HiZBuildPass::record(RecordContext& ctx, RenderState& state)
{
    if (state.hiz_levels == 0 || state.hiz_image == VK_NULL_HANDLE)
    {
        return;
    }
    VkCommandBuffer cmd = ctx.cmd();
    const uint32_t slot = state.frame_index;

    // The sources, in the order they are built: the camera's pyramid from the resolved
    // depth, then one per cascade from that cascade's shadow layer.
    std::array<BuildSource, kSourceCount> sources{};
    uint32_t source_count = 0;
    {
        BuildSource& camera = sources[source_count++];
        camera.handle = pass_output(state, OutputSlot::SceneDepth);
        camera.pyramid_index = 0;
        camera.levels = state.hiz_levels;
        camera.level0_width = state.extent.width;
        camera.level0_height = state.extent.height;
        // The projection whose depth this is: the camera view's, from the frame the depth
        // belongs to. The TAA jitter lands in the x/y rows, not in the Z coefficients the
        // conversion reads.
        camera.proj_a = state.cull_views[kVkCameraCullView].proj[2][2];
        camera.proj_b = state.cull_views[kVkCameraCullView].proj[3][2];
        camera.ortho = false;
    }
    for (uint32_t cascade = 0; cascade < state.shadow_cascade_count && cascade < kVkShadowCascades; ++cascade)
    {
        if (state.hiz_cascade_handles[cascade] == kInvalidHandle)
        {
            continue;
        }
        BuildSource& source = sources[source_count++];
        source.handle = pass_output(state, OutputSlot::ShadowMap);
        source.pyramid_index = 1 + cascade;
        source.levels = state.hiz_cascade_levels;
        source.level0_width = state.shadow_map_size;
        source.level0_height = state.shadow_map_size;
        const CullView& light_view = state.cull_views[1 + cascade];
        source.proj_a = light_view.proj[2][2];
        source.proj_b = light_view.proj[3][2];
        source.ortho = true;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.pipeline());
    auto& slot_sets = sets_[slot];
    auto& slot_views = cached_depth_views_[slot];
    auto& slot_layouts = cached_depth_layouts_[slot];

    for (uint32_t s = 0; s < source_count; ++s)
    {
        const BuildSource& source = sources[s];
        const bool camera = source.pyramid_index == 0;
        const VkImageView source_view =
            camera ? ctx.image_view(source.handle) : state.shadow_cascade_views[source.pyramid_index - 1];
        const VkImageLayout source_layout =
            camera ? ctx.layout(source.handle) : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        const VkImageView chain_view = camera ? state.hiz_view : state.hiz_cascade_views[source.pyramid_index - 1];

        // The depth view is a transient whose view can move when the pool reallocates, so the
        // set is rewritten when it does; each pyramid's own views are fixed per slot.
        if (slot_views[s] != source_view || slot_layouts[s] != source_layout || !set_initialized_[slot][s])
        {
            slot_views[s] = source_view;
            slot_layouts[s] = source_layout;
            set_initialized_[slot][s] = true;

            VkDescriptorImageInfo source_info{depth_sampler_, source_view, source_layout};
            VkDescriptorImageInfo chain_info{state.hiz_sampler, chain_view, VK_IMAGE_LAYOUT_GENERAL};
            std::array<VkDescriptorImageInfo, kMaxHiZLevels> level_infos{};
            const uint32_t level_count = std::min(source.levels, kMaxHiZLevels);
            for (uint32_t level = 0; level < kMaxHiZLevels; ++level)
            {
                // The array is sized for the maximum and the shader may index any of it (the
                // level comes from a push constant, so nothing bounds it statically), which
                // means every entry has to describe a real view even though only the first
                // `level_count` are ever read. Repeating level 0 is the cheapest valid view:
                // an unused descriptor whose value cannot be observed.
                const uint32_t pick = level < level_count ? level : 0;
                level_infos[level] = {VK_NULL_HANDLE,
                                      camera ? state.hiz_level_views[pick]
                                             : state.hiz_cascade_level_views[source.pyramid_index - 1][pick],
                                      VK_IMAGE_LAYOUT_GENERAL};
            }
            VkWriteDescriptorSet writes[3] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot_sets[s], 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &source_info, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot_sets[s], 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &chain_info, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot_sets[s], 2, 0, kMaxHiZLevels,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, level_infos.data(), nullptr, nullptr},
            };
            vkUpdateDescriptorSets(ctx_->device(), 3, writes, 0, nullptr);
        }

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.layout(), 0, 1, &slot_sets[s], 0,
                                nullptr);

        const VkImage pyramid_image = camera ? state.hiz_image : state.hiz_cascade_images[source.pyramid_index - 1];
        for (uint32_t level = 0; level < source.levels; ++level)
        {
            if (level > 0)
            {
                // Order this level after the parent it reads: one pass, so the graph cannot
                // see the hazard between the dispatches.
                hiz_level_barrier(cmd, pyramid_image, level - 1);
            }
            HiZBuildPC pc{};
            pc.proj_a = source.proj_a;
            pc.proj_b = source.proj_b;
            pc.level = static_cast<int32_t>(level);
            pc.ortho = source.ortho ? 1 : 0;
            vkCmdPushConstants(cmd, pipeline_.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

            const uint32_t width = hiz_level_dimension(source.level0_width, level);
            const uint32_t height = hiz_level_dimension(source.level0_height, level);
            vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// HiZDecidePass
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// TransparentCullPass
// ---------------------------------------------------------------------------

void TransparentCullPass::create(Context& ctx, RenderState& state)
{
    ctx_ = &ctx;

    VkDescriptorSetLayoutBinding bindings[2] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
    };
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 2;
    layout_ci.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &layout_ci, nullptr, &layout_));

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight * 2};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pool_ci, nullptr, &pool_));
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &layout_;
    for (VkDescriptorSet& set : sets_)
    {
        VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc, &set));
    }

    auto cs = compile_glsl(load_shader_file("transparent_cull.comp.glsl"), VK_SHADER_STAGE_COMPUTE_BIT,
                           "transparent_cull.comp.glsl");
    if (cs.empty())
    {
        spdlog::critical("Failed to compile the transparent cull shader");
        std::abort();
    }
    VkPushConstantRange push_constant{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TransparentCullPC)};
    pipeline_ = Pipeline::create_compute(ctx, cs, {state.scene_object_layout, layout_}, &push_constant, 1);
}

void TransparentCullPass::destroy(Context& ctx)
{
    pipeline_.destroy(ctx.device());
    if (pool_)
    {
        vkDestroyDescriptorPool(ctx.device(), pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
        sets_ = {};
    }
    if (layout_)
    {
        vkDestroyDescriptorSetLayout(ctx.device(), layout_, nullptr);
        layout_ = VK_NULL_HANDLE;
    }
}

void TransparentCullPass::declare(ResourceBuilder& b, RenderState& state)
{
    Frame& frame = *state.frame;
    if (frame.transparent_indirect_buffer == VK_NULL_HANDLE || state.hiz_decision_buffer == VK_NULL_HANDLE)
    {
        return;
    }
    b.read_buffer(frame.object_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.hiz_decision_buffer, BufferUsage::StorageRead);
    // Read *and* write: this pass reads the entries the CPU wrote for this frame and writes
    // back the ones a decision emptied. Declaring both is what orders it after the cull pass
    // (the frame's other user of the list) and before the scene pass, which draws it -- the
    // graph derives that from the hazard rather than from the order the passes were added.
    b.write_buffer(frame.transparent_indirect_buffer, BufferUsage::StorageWrite);
}

void TransparentCullPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    if (frame.transparent_count == 0 || frame.transparent_indirect_buffer == VK_NULL_HANDLE ||
        state.hiz_decision_buffer == VK_NULL_HANDLE)
    {
        return;
    }

    VkDescriptorSet set = sets_[state.frame_index];
    if (cached_list_[state.frame_index] != frame.transparent_indirect_buffer ||
        cached_decisions_[state.frame_index] != state.hiz_decision_buffer)
    {
        cached_list_[state.frame_index] = frame.transparent_indirect_buffer;
        cached_decisions_[state.frame_index] = state.hiz_decision_buffer;
        VkDescriptorBufferInfo list_info{frame.transparent_indirect_buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo decision_info{state.hiz_decision_buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr,
             &list_info, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr,
             &decision_info, nullptr},
        };
        vkUpdateDescriptorSets(ctx_->device(), 2, writes, 0, nullptr);
    }

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.pipeline());
    VkDescriptorSet sets[2] = {frame.object_set, set};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.layout(), 0, 2, sets, 0, nullptr);

    const bool stats = env_enabled("VKENGINE_CULL_STATS");
    TransparentCullPC pc{};
    pc.count = frame.transparent_count;
    // The camera's block: the transparent list is culled through the camera's decisions, so
    // its counters belong with the camera's rather than with a cascade's.
    pc.stats_base = stats ? kVkCameraCullView * kCullStatCount : 0xffffffffu;
    // Same switches as the opaque path, and for the same reasons: VKENGINE_NO_HIZ leaves the
    // list alone (so "the draw list shrank" and "what was drawn did not change" stay
    // separable), and VKENGINE_HIZ_COUNT_ONLY counts what a decision would have emptied while
    // still drawing it, which is how the decision's cost is measured apart from its saving.
    // VKENGINE_NO_HIZ_TRANSPARENT is the same idea one level down, like VKENGINE_NO_HIZ_CASCADE
    // is for the cascades: it turns this list's decisions off while leaving the camera's opaque
    // ones and the cascades' exactly as they were, which is what attributes a change in the
    // transparent pass to the transparent decisions rather than to the camera's.
    const bool enabled = state.hiz_enabled && !env_enabled("VKENGINE_NO_HIZ_TRANSPARENT");
    pc.use_hiz = enabled ? (env_enabled("VKENGINE_HIZ_COUNT_ONLY") ? 2u : 1u) : 0u;
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(ctx.cmd(), (pc.count + 63u) / 64u, 1, 1);
}

// ---------------------------------------------------------------------------
// HiZDecidePass
// ---------------------------------------------------------------------------

void HiZDecidePass::create(Context& ctx, RenderState& state)
{
    ctx_ = &ctx;
    auto cs =
        compile_glsl(load_shader_file("hiz_decide.comp.glsl"), VK_SHADER_STAGE_COMPUTE_BIT, "hiz_decide.comp.glsl");
    if (cs.empty())
    {
        spdlog::critical("Failed to compile Hi-Z decision shader");
        std::abort();
    }

    // binding 0: one pyramid per cull view (the camera's and each cascade's);
    // binding 1: this frame's decisions, for the next frame with this slot to apply.
    VkDescriptorSetLayoutBinding bindings[2] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT,
                                kVkCullViewCount),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
    };
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 2;
    layout_ci.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &layout_ci, nullptr, &layout_));

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * kVkCullViewCount},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight},
    };
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pool_ci, nullptr, &pool_));

    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &layout_;
    for (VkDescriptorSet& set : sets_)
    {
        VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc, &set));
    }

    VkPushConstantRange push_constant{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(HiZDecidePC)};
    pipeline_ = Pipeline::create_compute(ctx, cs, {state.scene_object_layout, layout_}, &push_constant, 1);
}

void HiZDecidePass::destroy(Context& ctx)
{
    pipeline_.destroy(ctx.device());
    if (pool_)
    {
        vkDestroyDescriptorPool(ctx.device(), pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
        sets_ = {};
    }
    if (layout_)
    {
        vkDestroyDescriptorSetLayout(ctx.device(), layout_, nullptr);
        layout_ = VK_NULL_HANDLE;
    }
}

void HiZDecidePass::declare(ResourceBuilder& b, RenderState& state)
{
    // The pyramids this pass samples are built earlier in the same frame, by the build pass.
    // Reading them here is also what leaves them in the read layout at the end of the frame,
    // which is the layout the cull pass of the next frame with this slot declares.
    if (state.hiz_handle != kInvalidHandle)
    {
        b.read_image(state.hiz_handle, ResourceUsage::ShaderRead);
    }
    for (uint32_t cascade = 0; cascade < state.shadow_cascade_count && cascade < kVkShadowCascades; ++cascade)
    {
        if (state.hiz_cascade_handles[cascade] != kInvalidHandle)
        {
            b.read_image(state.hiz_cascade_handles[cascade], ResourceUsage::ShaderRead);
        }
    }
    // Declared unconditionally, even when the decisions are not applied: the buffer is
    // written every frame either way, so the graph's view of the frame does not depend on a
    // switch -- a frame that changes shape between two runs is a frame that cannot be
    // compared with the other one.
    if (state.hiz_decision_write_buffer != VK_NULL_HANDLE)
    {
        b.write_buffer(state.hiz_decision_write_buffer, BufferUsage::StorageWrite);
    }
}

void HiZDecidePass::record(RecordContext& ctx, RenderState& state)
{
    if (state.object_count == 0 || state.hiz_decision_write_buffer == VK_NULL_HANDLE)
    {
        return; // zero groups: the pass stays in the graph but does no work
    }

    // The pyramids, in view order: index 0 is the camera's, 1.. are the cascades'. A view
    // without a chain gets the camera's view as a placeholder and is switched off in the
    // push constant: the descriptor array has to name real images, and the flag is what
    // decides whether they are read.
    VkImageView view_images[kVkCullViewCount]{};
    VkImageLayout view_layouts[kVkCullViewCount]{};
    int32_t view_mask = 0;
    bool any_view = false;
    for (uint32_t view = 0; view < kVkCullViewCount; ++view)
    {
        const ResourceHandle handle =
            view == kVkCameraCullView ? state.hiz_handle : state.hiz_cascade_handles[view - 1];
        if (view < state.cull_view_count && handle != kInvalidHandle)
        {
            view_images[view] = ctx.image_view(handle);
            view_layouts[view] = ctx.layout(handle);
            view_mask |= 1 << view;
            any_view = true;
        }
        else
        {
            view_images[view] = state.hiz_handle != kInvalidHandle ? ctx.image_view(state.hiz_handle) : VK_NULL_HANDLE;
            view_layouts[view] = state.hiz_handle != kInvalidHandle ? ctx.layout(state.hiz_handle)
                                                                    : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
    }
    if (!any_view || view_images[kVkCameraCullView] == VK_NULL_HANDLE)
    {
        return;
    }

    VkDescriptorSet set = sets_[state.frame_index];
    auto& slot_views = cached_views_[state.frame_index];
    auto& slot_layouts = cached_layouts_[state.frame_index];
    bool changed = cached_decision_buffers_[state.frame_index] != state.hiz_decision_write_buffer;
    for (uint32_t view = 0; view < kVkCullViewCount && !changed; ++view)
    {
        changed = slot_views[view] != view_images[view] || slot_layouts[view] != view_layouts[view];
    }
    if (changed)
    {
        std::array<VkDescriptorImageInfo, kVkCullViewCount> image_infos{};
        for (uint32_t view = 0; view < kVkCullViewCount; ++view)
        {
            slot_views[view] = view_images[view];
            slot_layouts[view] = view_layouts[view];
            image_infos[view] = {state.hiz_sampler, view_images[view], view_layouts[view]};
        }
        cached_decision_buffers_[state.frame_index] = state.hiz_decision_write_buffer;
        VkDescriptorBufferInfo decision_info{state.hiz_decision_write_buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, kVkCullViewCount,
             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image_infos.data(), nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr,
             &decision_info, nullptr},
        };
        vkUpdateDescriptorSets(ctx_->device(), 2, writes, 0, nullptr);
    }

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.pipeline());
    VkDescriptorSet sets[2] = {state.frame->object_set, set};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.layout(), 0, 2, sets, 0, nullptr);

    const bool stats = env_enabled("VKENGINE_CULL_STATS");
    HiZDecidePC pc{};
    pc.view_count = static_cast<int32_t>(std::min(state.cull_view_count, kVkCullViewCount));
    pc.view_mask = view_mask;
    pc.near_plane = state.camera != nullptr ? state.camera->near_plane() : 0.1f;
    pc.stats_base = stats ? 0u : 0xffffffffu;
    pc.stats_stride = kCullStatCount;
    // A diagnostic, not a tuning knob: the default is the value the design argues for (twice
    // the observed step), and moving it is how the certificate's other failure direction is
    // made reachable -- 0 certifies only the instance's current sphere, so any instance that
    // moves at all is withheld when the cull pass applies the decision, and the guard's
    // "it left the region" branch runs instead of never running.
    pc.motion_margin = env_float("VKENGINE_HIZ_MOTION_MARGIN", 2.0f);
    // The counters of this pass are zeroed by the cull pass, which runs earlier in the same
    // frame and clears each view's whole block; [7] is part of that block.
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    const uint32_t groups = (state.object_count + 63) / 64;
    vkCmdDispatch(ctx.cmd(), groups, 1, 1);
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
    pipeline_ = Pipeline::create_compute(ctx, cs, {state.scene_ubo_layout, state.lights_layout}, &push_constant, 1);
}

void ClusterPass::destroy(Context& ctx) { pipeline_.destroy(ctx.device()); }

void ClusterPass::declare(ResourceBuilder& b, RenderState& state)
{
    // Writes the per-tile light list + grid, read back by the scene fragment
    // shader; the graph inserts the compute -> fragment barrier automatically.
    b.read_buffer(state.lights_buffer, BufferUsage::StorageRead);
    b.write_buffer(state.tile_list_buffer, BufferUsage::StorageWrite);
    b.write_buffer(state.tile_grid_buffer, BufferUsage::StorageWrite);
}

void ClusterPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    // The camera's vertical fov / near / far (single source of truth in Camera).
    // Used only for the light -> screen-space footprint; the fragment shader
    // derives the tile from gl_FragCoord + the tile size carried in the UBO.
    constexpr uint32_t tile_px = 16;
    float tan_half = std::tan(glm::radians(state.camera->fov_degrees()) * 0.5f);
    float aspect = static_cast<float>(state.extent.width) / static_cast<float>(std::max(1u, state.extent.height));
    ClusterPC pc{glm::vec4(static_cast<float>(state.extent.width), static_cast<float>(state.extent.height),
                           static_cast<float>(tile_px), static_cast<float>(tile_px)),
                 glm::vec4(tan_half, tan_half * aspect, state.camera->near_plane(), state.camera->far_plane())};

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.pipeline());
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    VkDescriptorSet sets[2] = {frame.ubo_set, state.lights_set};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_.layout(), 0, 2, sets, 0, nullptr);

    uint32_t tiles_x = std::max(1u, (state.extent.width + tile_px - 1) / tile_px);
    uint32_t tiles_y = std::max(1u, (state.extent.height + tile_px - 1) / tile_px);
    vkCmdDispatch(ctx.cmd(), (tiles_x + kWorkgroup - 1) / kWorkgroup, (tiles_y + kWorkgroup - 1) / kWorkgroup, 1);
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
    // Depth bias for a D32_SFLOAT shadow map. VkPipelineRasterizationStateCreateInfo's
    // constant factor is expressed in units of the depth format's smallest
    // resolvable difference r, NOT in normalized [0,1] depth: for a 32-bit float
    // depth buffer r = 2^-23 (~1.2e-7), so the GL-style "constant = 1.0" that is
    // conventional for UNORM depth is ~1e-7 here and leaves the map unprotected.
    // The slope factor dominates on surfaces at an angle to the light.
    pipeline_ = Pipeline::create(ctx, vs, fs, vertex_layout, {state.scene_object_layout}, &push_constant, 1, {},
                                 state.depth_format, VK_SAMPLE_COUNT_1_BIT, 1.25f, 2.5f);
}

void ShadowPass::destroy(Context& ctx) { pipeline_.destroy(ctx.device()); }

void ShadowPass::declare(ResourceBuilder& b, RenderState& state)
{
    Frame& frame = *state.frame;
    // The side comes from the state rather than a constant here: the graph descriptor is
    // what this pass sizes its own rendering from (ctx.extent), so a descriptor that named
    // a different extent than the image would set a viewport larger than the attachment.
    // --shadow-map-size changes the image, and this is what made it a config that did not
    // work.
    ImageDesc desc{
        state.depth_format,
        {state.shadow_map_size, state.shadow_map_size},
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_SAMPLE_COUNT_1_BIT,
        1,
        3};
    shadow_handle_ = b.add_external_image("shadowMap", state.shadow_image, state.shadow_view, desc,
                                          VK_IMAGE_LAYOUT_UNDEFINED, ResourceUsage::DepthWrite);
    pass_output(state, OutputSlot::ShadowMap) = shadow_handle_;
    // Each cascade draws from its own cull result (see CullPass), so the graph
    // inserts a compute -> draw-indirect barrier per cascade here. The tables are
    // sized for the maximum cascade count, so all of them are declared: a run that
    // renders fewer cascades simply never reads the extra pairs.
    for (uint32_t cascade = 0; cascade < kVkShadowCascades; ++cascade)
    {
        b.read_buffer(frame.cascade_indirect_buffer[cascade], BufferUsage::IndirectRead);
        b.read_buffer(frame.cascade_count_buffer[cascade], BufferUsage::IndirectRead);
    }
    b.read_buffer(frame.object_buffer, BufferUsage::StorageRead);
}

void ShadowPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    VkClearValue clear_depth;
    clear_depth.depthStencil = {1.0f, 0u};
    VkExtent2D extent = ctx.extent(shadow_handle_);
    VkDescriptorSet shadow_set = frame.object_set;
    VkDeviceSize zero = 0;

    // Render one depth layer per cascade, each with its own light view-projection and
    // its own culled draw list.
    //
    // Two counts are in play here. `shadow_cascade_count` is what the shading path
    // assumes -- the scene shader samples a fixed cascade chain -- so the map has to be
    // treated as fully written for the image to be interpretable at all.
    // `rendered_shadow_cascades` is how many layers this run actually writes; the
    // diagnostic override lowers only that one, so skipped layers keep the previous
    // frame's depth. The image is then knowingly wrong and the timings are valid, which
    // is exactly what that measurement needs.
    const uint32_t cascade_count =
        std::min(std::min(state.rendered_shadow_cascades, state.shadow_cascade_count), kVkShadowCascades);
    for (uint32_t c = 0; c < cascade_count; ++c)
    {
        VkRenderingAttachmentInfo depth_att =
            rendering_attachment(state.shadow_cascade_views[c], ctx.layout(shadow_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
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
        vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.cascade_indirect_buffer[c], 0, frame.cascade_count_buffer[c], 0,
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
                                     std::vector<VkFormat>{state.color_format, state.velocity_format},
                                     state.depth_format, state.samples, 0.0f, 0.0f,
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
    Frame& frame = *state.frame;
    color_handle_ = b.add_image("sceneColor",
                                {state.color_format, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, state.samples},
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
                     // TRANSFER_SRC is for --dump-velocity: the TAA pass copies this image out
                     // while it is still the frame's, and an image without the usage flag is a
                     // copy the validation layer rejects rather than a copy that is allowed to
                     // happen to work.
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_SAMPLE_COUNT_1_BIT},
                    ResourceUsage::ColorWrite);
    depth_handle_ = b.add_image(
        "sceneDepth", {state.depth_format, state.extent, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, state.samples},
        ResourceUsage::DepthWrite);
    depth_resolve_handle_ = b.add_image(
        "sceneDepthResolve",
        {state.depth_format, state.extent,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         VK_SAMPLE_COUNT_1_BIT},
        ResourceUsage::DepthWrite);
    b.read_image(pass_output(state, OutputSlot::ShadowMap), ResourceUsage::DepthRead);
    // SSBO / indirect buffers consumed by the draws; all graph-barriered.
    b.read_buffer(frame.indirect_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.draw_count_buffer, BufferUsage::IndirectRead);
    b.read_buffer(frame.object_buffer, BufferUsage::StorageRead);
    b.read_buffer(frame.transparent_indirect_buffer, BufferUsage::IndirectRead);
    b.read_buffer(state.tile_list_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.tile_grid_buffer, BufferUsage::StorageRead);
    b.read_buffer(state.lights_buffer, BufferUsage::StorageRead);
    pass_output(state, OutputSlot::SceneColor) = resolve_handle_;
    pass_output(state, OutputSlot::SceneVelocity) = velocity_handle_;
    pass_output(state, OutputSlot::SceneDepth) = depth_resolve_handle_;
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
    SkyPC sky_pc{inv_view_proj, state.prev_view_proj};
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
        // The count word sits after the full command array, which is sized by the
        // buffer's capacity rather than the live object count.
        uint32_t count_offset = state.object_capacity * sizeof(VkDrawIndexedIndirectCommand);
        vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.transparent_indirect_buffer, 0,
                                      frame.transparent_indirect_buffer, count_offset, state.object_capacity,
                                      sizeof(VkDrawIndexedIndirectCommand));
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

    VkDescriptorSetLayoutBinding bindings[5] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        desc_set_layout_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        desc_set_layout_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        // Resolved scene depth, used to reject history across depth edges.
        desc_set_layout_binding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
    };
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 5;
    layout_ci.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layout_ci, nullptr, &set_layout_));
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * 5};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool_));
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout_;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc_info, &sets_[i]));
    }

    auto vs = compile_glsl(load_shader_file("taa.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "taa.vert.glsl");
    auto fs = compile_glsl(load_shader_file("taa.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "taa.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile taa shaders");
        std::abort();
    }
    VertexLayout empty_layout;
    VkPushConstantRange taa_push_constant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 2 * sizeof(glm::vec4)};
    pipeline_ = Pipeline::create(ctx, vs, fs, empty_layout, {set_layout_}, &taa_push_constant, 1,
                                 std::vector<VkFormat>{state.color_format, state.color_format}, VK_FORMAT_UNDEFINED,
                                 VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    VK_CHECK(vkCreateSampler(device, &sampler_info, nullptr, &sampler_));

    // Ping-pong history images, presented in the layouts the first frame expects:
    // history[0] is read first (COLOR_ATTACHMENT), history[1] is written first.
    for (int i = 0; i < 2; ++i)
    {
        VkImageCreateInfo image_info = image_ci(state.color_format, state.extent,
                                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        VmaAllocationCreateInfo image_alloc_info{};
        image_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(
            vmaCreateImage(ctx.allocator(), &image_info, &image_alloc_info, &history_[i], &history_alloc_[i], nullptr));
        VkImageViewCreateInfo view_info = image_view_ci(history_[i], state.color_format, VK_IMAGE_ASPECT_COLOR_BIT);
        VK_CHECK(vkCreateImageView(device, &view_info, nullptr, &history_view_[i]));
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
    history_valid_ = false;
    cached_views_ = {};
    cached_layouts_ = {};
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
    b.read_image(pass_output(state, OutputSlot::SceneColor), ResourceUsage::ShaderRead);
    b.read_image(pass_output(state, OutputSlot::SceneVelocity), ResourceUsage::ShaderRead);
    b.read_image(pass_output(state, OutputSlot::Ao), ResourceUsage::ShaderRead);
    // Depth drives the disocclusion test: the history is only valid where the
    // reprojected pixel was on the same surface.
    b.read_image(pass_output(state, OutputSlot::SceneDepth), ResourceUsage::DepthRead);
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
    pass_output(state, OutputSlot::TaaOutput) = output_handle_;
}

void TaaPass::record(RecordContext& ctx, RenderState& state)
{
    VkDescriptorImageInfo current_info{sampler_, ctx.image_view(pass_output(state, OutputSlot::SceneColor)),
                                       ctx.layout(pass_output(state, OutputSlot::SceneColor))};
    VkDescriptorImageInfo velocity_info{sampler_, ctx.image_view(pass_output(state, OutputSlot::SceneVelocity)),
                                        ctx.layout(pass_output(state, OutputSlot::SceneVelocity))};
    VkDescriptorImageInfo history_info{sampler_, ctx.image_view(history_read_), ctx.layout(history_read_)};
    VkDescriptorImageInfo ao_info{sampler_, ctx.image_view(pass_output(state, OutputSlot::Ao)),
                                  ctx.layout(pass_output(state, OutputSlot::Ao))};
    VkDescriptorImageInfo depth_info{sampler_, ctx.image_view(pass_output(state, OutputSlot::SceneDepth)),
                                     ctx.layout(pass_output(state, OutputSlot::SceneDepth))};
    VkDescriptorImageInfo image_infos[5] = {current_info, velocity_info, history_info, ao_info, depth_info};
    update_set_if_changed(ctx_->device(), sets_[state.frame_index], image_infos, 5,
                          cached_views_[state.frame_index].data(), cached_layouts_[state.frame_index].data());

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
    // Static-pixel feedback. VKENGINE_TAA_FEEDBACK overrides it for diagnosis: a
    // low value (0) bypasses history entirely, which separates "the current frame
    // is wrong" from "history accumulation is wrong".
    const float feedback = env_float("VKENGINE_TAA_FEEDBACK", 0.96f);
    // Mirrors the push_constant block in taa.frag.glsl: the feedback/AO/jitter
    // vector plus the near/far planes the shader needs to linearize the depth it
    // uses for the disocclusion test.
    struct TaaParams
    {
        glm::vec4 params;
        glm::vec4 proj;
    };
    TaaParams taa_params{};
    taa_params.params = glm::vec4(history_valid_ ? feedback : 0.0f, state.ao_strength, state.jitter_velocity.x,
                                  state.jitter_velocity.y);
    taa_params.proj = glm::vec4(state.camera->near_plane(), state.camera->far_plane(), 0.0f, 0.0f);
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(taa_params), &taa_params);
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1,
                            &sets_[state.frame_index], 0, nullptr);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
    history_valid_ = true;

    // --dump-velocity copies the motion vectors out here, and only when it was asked for.
    // The target is a graph transient whose last reader is this pass, so a copy recorded
    // after the graph has run would read memory the bloom or post pass may already have
    // taken over; this is the point where the data is still this frame's. The pass declares
    // the image as ShaderRead, so the layout goes back to that before the pass ends and the
    // graph's model of the resource stays true.
    if (state.velocity_dump_buffer != VK_NULL_HANDLE)
    {
        const ResourceHandle velocity = pass_output(state, OutputSlot::SceneVelocity);
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        barrier.oldLayout = ctx.layout(velocity);
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = ctx.image(velocity);
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(ctx.cmd(), &dep);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {ctx.extent(velocity).width, ctx.extent(velocity).height, 1};
        vkCmdCopyImageToBuffer(ctx.cmd(), ctx.image(velocity), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               state.velocity_dump_buffer, 1, &region);

        barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDependencyInfo restore{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        restore.imageMemoryBarrierCount = 1;
        restore.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(ctx.cmd(), &restore);
        state.velocity_dump_written = true;
    }
}

// ---------------------------------------------------------------------------
// BloomPass
// ---------------------------------------------------------------------------

void BloomPass::create(Context& ctx, RenderState& state)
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
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layout_ci, nullptr, &set_layout_));
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * kStages * 2};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight * kStages;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool_));
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout_;
    for (uint32_t i = 0; i < kMaxFramesInFlight * kStages; ++i)
    {
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc_info, &stage_sets_[i]));
    }

    auto vs = compile_glsl(load_shader_file("post.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
    auto down_fs =
        compile_glsl(load_shader_file("bloom_down.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "bloom_down.frag.glsl");
    auto up_fs =
        compile_glsl(load_shader_file("bloom_up.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "bloom_up.frag.glsl");
    if (vs.empty() || down_fs.empty() || up_fs.empty())
    {
        spdlog::critical("Failed to compile bloom shaders");
        std::abort();
    }
    VertexLayout empty_layout;
    VkPushConstantRange push_constant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(glm::vec4)};
    down_pipeline_ =
        Pipeline::create(ctx, vs, down_fs, empty_layout, {set_layout_}, &push_constant, 1,
                         std::vector<VkFormat>{state.color_format}, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
    up_pipeline_ =
        Pipeline::create(ctx, vs, up_fs, empty_layout, {set_layout_}, nullptr, 0,
                         std::vector<VkFormat>{state.color_format}, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    VK_CHECK(vkCreateSampler(device, &sampler_info, nullptr, &sampler_));
    // Fresh sets have undefined descriptors; the caches must not suppress the
    // first writes (view handles can be recycled after a pool reset).
    set_views_ = {};
    set_layouts_ = {};
}

void BloomPass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    if (pool_)
        vkDestroyDescriptorPool(device, pool_, nullptr);
    if (set_layout_)
        vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
    if (sampler_)
        vkDestroySampler(device, sampler_, nullptr);
    down_pipeline_.destroy(device);
    up_pipeline_.destroy(device);
}

void BloomPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.read_image(pass_output(state, OutputSlot::TaaOutput), ResourceUsage::ShaderRead);
    VkExtent2D half{std::max(1u, state.extent.width / 2), std::max(1u, state.extent.height / 2)};
    VkExtent2D quarter{std::max(1u, state.extent.width / 4), std::max(1u, state.extent.height / 4)};
    VkExtent2D eighth{std::max(1u, state.extent.width / 8), std::max(1u, state.extent.height / 8)};
    half_handle_ = b.add_image(
        "bloomHalf", {state.color_format, half, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
        ResourceUsage::ColorWrite);
    quarter_handle_ = b.add_image(
        "bloomQuarter", {state.color_format, quarter, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
        ResourceUsage::ColorWrite);
    eighth_handle_ = b.add_image(
        "bloomEighth", {state.color_format, eighth, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
        ResourceUsage::ColorWrite);
    up_handle_ = b.add_image(
        "bloomUp", {state.color_format, half, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
        ResourceUsage::ColorWrite);
    pass_output(state, OutputSlot::Bloom) = up_handle_;
}

void BloomPass::record(RecordContext& ctx, RenderState& state)
{
    VkDevice device = ctx_->device();
    VkImageLayout read_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const uint32_t base = state.frame_index * kStages;

    // Each stage has its own set: updating a set that is already bound in the
    // command buffer being recorded would invalidate it, and the stages run
    // back-to-back. Unchanged bindings skip the update once the pool is warm.
    auto update_stage = [&](uint32_t stage, VkImageView src_view, VkImageLayout src_layout, VkImageView add_view,
                            VkImageLayout add_layout) -> VkDescriptorSet
    {
        VkDescriptorSet set = stage_sets_[base + stage];
        auto& set_views = set_views_[base + stage];
        auto& set_layouts = set_layouts_[base + stage];
        VkDescriptorImageInfo infos[2] = {{sampler_, src_view, src_layout}, {sampler_, add_view, add_layout}};
        bool changed = false;
        for (uint32_t i = 0; i < 2; ++i)
        {
            if (set_views[i] != infos[i].imageView || set_layouts[i] != infos[i].imageLayout)
            {
                set_views[i] = infos[i].imageView;
                set_layouts[i] = infos[i].imageLayout;
                changed = true;
            }
        }
        if (changed)
        {
            VkWriteDescriptorSet writes[2]{};
            for (uint32_t i = 0; i < 2; ++i)
            {
                writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                writes[i].dstSet = set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[i].pImageInfo = &infos[i];
            }
            vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        }
        return set;
    };

    VkImageLayout taa_layout = ctx.layout(pass_output(state, OutputSlot::TaaOutput));
    VkImageView taa_view = ctx.image_view(pass_output(state, OutputSlot::TaaOutput));

    // Stage 1: full-res HDR -> half. Exposure is applied exactly once, here.
    VkDescriptorSet set = update_stage(0, taa_view, taa_layout, taa_view, taa_layout);
    {
        glm::vec4 pc(state.exposure, 1.0f, 0.5f, 1.0f);
        draw_fullscreen(ctx.cmd(), down_pipeline_, set, ctx.image_view(half_handle_), ctx.layout(half_handle_),
                        ctx.extent(half_handle_), &pc);
        transition_color_image(ctx.cmd(), ctx.image(half_handle_), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               read_layout, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                               VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    // Stage 2: half -> quarter.
    set = update_stage(1, ctx.image_view(half_handle_), read_layout, ctx.image_view(half_handle_), read_layout);
    {
        glm::vec4 pc(1.0f, 0.0f, 0.0f, 0.0f);
        draw_fullscreen(ctx.cmd(), down_pipeline_, set, ctx.image_view(quarter_handle_), ctx.layout(quarter_handle_),
                        ctx.extent(quarter_handle_), &pc);
        transition_color_image(ctx.cmd(), ctx.image(quarter_handle_), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               read_layout, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                               VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    // Stage 3: quarter -> eighth.
    set = update_stage(2, ctx.image_view(quarter_handle_), read_layout, ctx.image_view(quarter_handle_), read_layout);
    {
        glm::vec4 pc(1.0f, 0.0f, 0.0f, 0.0f);
        draw_fullscreen(ctx.cmd(), down_pipeline_, set, ctx.image_view(eighth_handle_), ctx.layout(eighth_handle_),
                        ctx.extent(eighth_handle_), &pc);
        transition_color_image(ctx.cmd(), ctx.image(eighth_handle_), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               read_layout, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                               VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    // Stage 4: eighth (bilinear upsample) + quarter -> half-res composite.
    set = update_stage(3, ctx.image_view(eighth_handle_), read_layout, ctx.image_view(quarter_handle_), read_layout);
    draw_fullscreen(ctx.cmd(), up_pipeline_, set, ctx.image_view(up_handle_), ctx.layout(up_handle_),
                    ctx.extent(up_handle_), nullptr);
}

// ---------------------------------------------------------------------------
// SsaoPass
// ---------------------------------------------------------------------------

void SsaoPass::create(Context& ctx, RenderState& state)
{
    VkDevice device = ctx.device();
    ctx_ = &ctx;

    // Stage 1 (hemisphere sampling): single depth input.
    VkDescriptorSetLayoutBinding binding =
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_ci.bindingCount = 1;
    layout_ci.pBindings = &binding;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layout_ci, nullptr, &set_layout_));
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool_));
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout_;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc_info, &sets_[i]));
    }

    // Stage 2 (bilateral blur): raw AO + depth inputs.
    VkDescriptorSetLayoutBinding blur_bindings[2] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
    };
    VkDescriptorSetLayoutCreateInfo blur_layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    blur_layout_ci.bindingCount = 2;
    blur_layout_ci.pBindings = blur_bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &blur_layout_ci, nullptr, &blur_set_layout_));
    VkDescriptorPoolSize blur_pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * 2};
    VkDescriptorPoolCreateInfo blur_pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    blur_pool_ci.maxSets = kMaxFramesInFlight;
    blur_pool_ci.poolSizeCount = 1;
    blur_pool_ci.pPoolSizes = &blur_pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &blur_pool_ci, nullptr, &blur_pool_));
    VkDescriptorSetAllocateInfo blur_alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    blur_alloc_info.descriptorPool = blur_pool_;
    blur_alloc_info.descriptorSetCount = 1;
    blur_alloc_info.pSetLayouts = &blur_set_layout_;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        VK_CHECK(vkAllocateDescriptorSets(device, &blur_alloc_info, &blur_sets_[i]));
    }

    auto vs = compile_glsl(load_shader_file("post.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
    auto fs = compile_glsl(load_shader_file("ssao.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "ssao.frag.glsl");
    auto blur_fs =
        compile_glsl(load_shader_file("ssao_blur.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "ssao_blur.frag.glsl");
    if (vs.empty() || fs.empty() || blur_fs.empty())
    {
        spdlog::critical("Failed to compile ssao shaders");
        std::abort();
    }
    VertexLayout empty_layout;
    VkPushConstantRange push_constant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SsaoPC)};
    pipeline_ = Pipeline::create(ctx, vs, fs, empty_layout, {set_layout_}, &push_constant, 1,
                                 std::vector<VkFormat>{state.ao_format}, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
    // The blur needs near/far to linearize the window depth it samples.
    VkPushConstantRange blur_push_constant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(glm::vec4)};
    blur_pipeline_ =
        Pipeline::create(ctx, vs, blur_fs, empty_layout, {blur_set_layout_}, &blur_push_constant, 1,
                         std::vector<VkFormat>{state.ao_format}, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    VK_CHECK(vkCreateSampler(device, &sampler_info, nullptr, &sampler_));
    cached_views_ = {};
    cached_layouts_ = {};
    blur_cached_views_ = {};
    blur_cached_layouts_ = {};
}

void SsaoPass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    if (blur_pool_)
        vkDestroyDescriptorPool(device, blur_pool_, nullptr);
    if (blur_set_layout_)
        vkDestroyDescriptorSetLayout(device, blur_set_layout_, nullptr);
    if (pool_)
        vkDestroyDescriptorPool(device, pool_, nullptr);
    if (set_layout_)
        vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
    if (sampler_)
        vkDestroySampler(device, sampler_, nullptr);
    blur_pipeline_.destroy(device);
    pipeline_.destroy(device);
}

void SsaoPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.read_image(pass_output(state, OutputSlot::SceneDepth), ResourceUsage::DepthRead);
    ao_raw_handle_ =
        b.add_image("ssaoRaw",
                    {state.ao_format, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     VK_SAMPLE_COUNT_1_BIT},
                    ResourceUsage::ColorWrite);
    ao_handle_ = b.add_image("ssaoAO",
                             {state.ao_format, state.extent,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_1_BIT},
                             ResourceUsage::ColorWrite);
    pass_output(state, OutputSlot::Ao) = ao_handle_;
}

void SsaoPass::record(RecordContext& ctx, RenderState& state)
{
    // Diagnostic bypass: VKENGINE_NO_SSAO makes the pass emit an unoccluded AO
    // buffer, isolating SSAO while chasing a rendering artifact. BOTH buffers must
    // be cleared to white: the TAA pass consumes the blurred one, but leaving the
    // raw one undefined would make the graph feed the blur stage uninitialized
    // memory on the next frame.
    static const bool ssao_disabled = env_enabled("VKENGINE_NO_SSAO");
    if (ssao_disabled)
    {
        VkClearValue clear_color;
        clear_color.color = {{1.0f, 1.0f, 1.0f, 1.0f}};
        for (ResourceHandle handle : {ao_raw_handle_, ao_handle_})
        {
            VkRenderingAttachmentInfo color_att =
                rendering_attachment(ctx.image_view(handle), ctx.layout(handle), VK_ATTACHMENT_LOAD_OP_CLEAR,
                                     VK_ATTACHMENT_STORE_OP_STORE, clear_color);
            VkRenderingInfo rendering_info = rendering_ci(ctx.extent(handle), &color_att, 1, nullptr);
            vkCmdBeginRendering(ctx.cmd(), &rendering_info);
            vkCmdEndRendering(ctx.cmd());
        }
        return;
    }

    // Stage 1: hemisphere sampling into the raw AO buffer.
    {
        VkDescriptorImageInfo image_info{sampler_, ctx.image_view(pass_output(state, OutputSlot::SceneDepth)),
                                         ctx.layout(pass_output(state, OutputSlot::SceneDepth))};
        update_set_if_changed(ctx_->device(), sets_[state.frame_index], &image_info, 1,
                              cached_views_[state.frame_index].data(), cached_layouts_[state.frame_index].data());
        VkClearValue clear_color;
        clear_color.color = {{1.0f, 1.0f, 1.0f, 1.0f}};
        VkRenderingAttachmentInfo color_att =
            rendering_attachment(ctx.image_view(ao_raw_handle_), ctx.layout(ao_raw_handle_),
                                 VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clear_color);
        VkRenderingInfo rendering_info = rendering_ci(ctx.extent(ao_raw_handle_), &color_att, 1, nullptr);
        vkCmdBeginRendering(ctx.cmd(), &rendering_info);
        set_viewport_and_scissor(ctx.cmd(), ctx.extent(ao_raw_handle_));
        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.pipeline());
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_.layout(), 0, 1,
                                &sets_[state.frame_index], 0, nullptr);
        float aspect = static_cast<float>(state.extent.width) / static_cast<float>(std::max(1u, state.extent.height));
        SsaoPC pc{glm::vec4(state.jitter, 0.0f, 0.0f),
                  glm::vec4(std::tan(glm::radians(30.0f)), std::tan(glm::radians(30.0f)) * aspect, 0.1f, 100.0f),
                  glm::vec4(0.3f, 1.0f, 0.02f, 0.0f)};
        vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cmd());
    }

    // Make the raw AO readable by the blur stage.
    transition_color_image(ctx.cmd(), ctx.image(ao_raw_handle_), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // Stage 2: depth-aware bilateral blur into the final AO buffer.
    {
        VkDescriptorImageInfo image_infos[2] = {
            {sampler_, ctx.image_view(ao_raw_handle_), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler_, ctx.image_view(pass_output(state, OutputSlot::SceneDepth)),
             ctx.layout(pass_output(state, OutputSlot::SceneDepth))}};
        update_set_if_changed(ctx_->device(), blur_sets_[state.frame_index], image_infos, 2,
                              blur_cached_views_[state.frame_index].data(),
                              blur_cached_layouts_[state.frame_index].data());

        VkClearValue clear_color;
        clear_color.color = {{1.0f, 1.0f, 1.0f, 1.0f}};
        VkRenderingAttachmentInfo color_att =
            rendering_attachment(ctx.image_view(ao_handle_), ctx.layout(ao_handle_), VK_ATTACHMENT_LOAD_OP_CLEAR,
                                 VK_ATTACHMENT_STORE_OP_STORE, clear_color);
        VkRenderingInfo rendering_info = rendering_ci(ctx.extent(ao_handle_), &color_att, 1, nullptr);
        vkCmdBeginRendering(ctx.cmd(), &rendering_info);
        set_viewport_and_scissor(ctx.cmd(), ctx.extent(ao_handle_));
        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, blur_pipeline_.pipeline());
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, blur_pipeline_.layout(), 0, 1,
                                &blur_sets_[state.frame_index], 0, nullptr);
        const glm::vec4 depth_range(state.camera->near_plane(), state.camera->far_plane(), 0.0f, 0.0f);
        vkCmdPushConstants(ctx.cmd(), blur_pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(depth_range),
                           &depth_range);
        vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cmd());
    }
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
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layout_ci, nullptr, &set_layout_));
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * 2};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kMaxFramesInFlight;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VK_CHECK(vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool_));
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &set_layout_;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc_info, &sets_[i]));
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
        glm::vec4 params; // exposure, bloom intensity, unused, unused
        glm::vec4 grade; // contrast, saturation, unused, unused
        glm::vec4 sharpen; // sharpen amount, 0,0,0
        glm::vec4 aa; // FXAA amount, 0,0,0
    };
    static_assert(sizeof(PostParams) == 64);
    VkPushConstantRange push_constant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostParams)};
    pipeline_ = Pipeline::create(ctx, vs, fs, empty_layout, {set_layout_}, &push_constant, 1,
                                 std::vector<VkFormat>{state.swap_format}, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo sampler_info = sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    VK_CHECK(vkCreateSampler(device, &sampler_info, nullptr, &sampler_));
    cached_views_ = {};
    cached_layouts_ = {};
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
    b.read_image(pass_output(state, OutputSlot::TaaOutput), ResourceUsage::ShaderRead);
    b.read_image(pass_output(state, OutputSlot::Bloom), ResourceUsage::ShaderRead);
    ImageDesc swap_desc{state.swap_format, state.extent,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    present_handle_ = b.add_external_image("swapchain", swap_image_, swap_view_, swap_desc, VK_IMAGE_LAYOUT_UNDEFINED,
                                           ResourceUsage::ColorWrite);
    pass_output(state, OutputSlot::Present) = present_handle_;
}

void PostPass::record(RecordContext& ctx, RenderState& state)
{
    VkDescriptorImageInfo image_infos[2] = {
        {sampler_, ctx.image_view(pass_output(state, OutputSlot::TaaOutput)),
         ctx.layout(pass_output(state, OutputSlot::TaaOutput))},
        {sampler_, ctx.image_view(pass_output(state, OutputSlot::Bloom)),
         ctx.layout(pass_output(state, OutputSlot::Bloom))},
    };
    update_set_if_changed(ctx_->device(), sets_[state.frame_index], image_infos, 2,
                          cached_views_[state.frame_index].data(), cached_layouts_[state.frame_index].data());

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
    // The same layout create() asserts on; it is declared twice because the two use
    // sites are a pipeline creation and a per-frame fill, and C++ has no way to share
    // a local struct between them without hoisting it out of the function.
    struct PostParams
    {
        glm::vec4 params;
        glm::vec4 grade;
        glm::vec4 sharpen;
        glm::vec4 aa; // FXAA amount
    };
    PostParams params{};
    // x = 1.0: exposure is applied exactly once, by the first bloom stage, which
    // thresholds the exposed signal. Applying it again here would square the
    // user's exposure setting.
    params.params = glm::vec4(1.0f, state.bloom_intensity, 0.0f, 0.0f);
    params.grade = glm::vec4(state.contrast, state.saturation, 0.0f, 0.0f);
    // Attenuate the unsharp mask while the camera turns. The mask amplifies edge
    // contrast, which includes the frame-to-frame difference the temporal
    // accumulation has not resolved yet, so it makes the motion transient
    // (crawling jaggies on high-contrast lines) more visible. Being a single
    // global factor it costs nothing, and the filter returns to full strength as
    // soon as the view settles.
    //
    // The curve is gentle on purpose: the scene's own idle orbit runs at about
    // 0.16 rad/s and must keep the full effect, so only a deliberate fast turn
    // (roughly 1-3 rad/s, e.g. dragging the mouse quickly) meaningfully backs it
    // off. VKENGINE_SHARPEN_MOTION overrides the constant for tuning; 0 disables
    // the attenuation entirely.
    static const float k_motion_scale = env_float("VKENGINE_SHARPEN_MOTION", 1.0f);
    const float sharpen_motion_scale = 1.0f / (1.0f + state.camera_angular_speed * k_motion_scale);
    params.sharpen = glm::vec4(state.sharpen * sharpen_motion_scale, 0.0f, 0.0f, 0.0f);
    // FXAA, last in the chain. VKENGINE_FXAA overrides the amount for diagnosis: 0
    // leaves the filter off entirely, which is how its effect was separated from the
    // temporal accumulator's.
    static const float k_fxaa_amount = env_float("VKENGINE_FXAA", 1.0f);
    params.aa = glm::vec4(k_fxaa_amount, 0.0f, 0.0f, 0.0f);
    vkCmdPushConstants(ctx.cmd(), pipeline_.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(params), &params);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());

    // --dump-color copies the finished frame out here, before the UI pass draws its overlay
    // into the same image: the overlay carries the frame rate, so a dump taken after it would
    // differ between two runs of the same scene for reasons that have nothing to do with what
    // is being checked. As in the TAA pass, the layout goes back to what this pass declared
    // before it ends, so the graph's model of the swapchain image stays true and the UI pass
    // finds it where it expects to.
    if (state.color_dump_buffer != VK_NULL_HANDLE && present_handle_ != kInvalidHandle)
    {
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        barrier.oldLayout = ctx.layout(present_handle_);
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = ctx.image(present_handle_);
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(ctx.cmd(), &dep);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        const VkExtent2D extent = ctx.extent(present_handle_);
        region.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(ctx.cmd(), ctx.image(present_handle_), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               state.color_dump_buffer, 1, &region);

        barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkDependencyInfo restore{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        restore.imageMemoryBarrierCount = 1;
        restore.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(ctx.cmd(), &restore);
        state.color_dump_written = true;
    }
}

// ---------------------------------------------------------------------------
// UiPass
// ---------------------------------------------------------------------------

void UiPass::create(Context&, RenderState&) {}
void UiPass::destroy(Context&) {}
void UiPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.write_image(pass_output(state, OutputSlot::Present), ResourceUsage::ColorWrite);
}
void UiPass::record(RecordContext& ctx, RenderState& state)
{
    VkClearValue clear_color;
    clear_color.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingAttachmentInfo color_att = rendering_attachment(
        ctx.image_view(pass_output(state, OutputSlot::Present)), ctx.layout(pass_output(state, OutputSlot::Present)),
        VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, clear_color);
    VkRenderingInfo rendering_info =
        rendering_ci(ctx.extent(pass_output(state, OutputSlot::Present)), &color_att, 1, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &rendering_info);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), ctx.cmd());
    vkCmdEndRendering(ctx.cmd());
}

} // namespace vkengine
