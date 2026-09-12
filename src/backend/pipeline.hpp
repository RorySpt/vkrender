#pragma once

#include "core/vk_types.hpp"

#include <string>
#include <vector>

namespace vkengine
{

class Context;

// Compiles GLSL source into SPIR-V at runtime via shaderc. Returns an empty
// vector on failure.
std::vector<uint32_t> compile_glsl(const std::string& source, VkShaderStageFlagBits stage, const char* filename);

// Same compilation, but bypassing the on-disk SPIR-V cache. Used by the
// build-time shader validation target so it always compiles the sources as they
// are on disk instead of accepting a stale cache entry.
std::vector<uint32_t> compile_glsl_only(const std::string& source, VkShaderStageFlagBits stage, const char* filename);

// Loads a shader source file from the shader directory baked in at build time.
std::string load_shader_file(const char* filename);

struct VertexLayout
{
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attributes;
};

// One colour attachment's blend state and channel mask.
//
// Per attachment rather than one flag for the whole pipeline: the hybrid path writes
// attachments with genuinely different rules in one draw (the transparent pass blends
// HDR colour while it must not touch velocity at all), and a single "blend" flag
// applies the same state to every target -- which is how the transparent pass ended up
// blending its motion vectors into the opaque ones.
struct ColorAttachmentState
{
    bool blend_enable = false;
    VkBlendFactor src_color = VK_BLEND_FACTOR_SRC_ALPHA;
    VkBlendFactor dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    VkBlendOp color_op = VK_BLEND_OP_ADD;
    VkBlendFactor src_alpha = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst_alpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    VkBlendOp alpha_op = VK_BLEND_OP_ADD;
    VkColorComponentFlags write_mask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    // Source-alpha over destination, the rule an unlit blend needs.
    static ColorAttachmentState alpha_blend()
    {
        ColorAttachmentState state;
        state.blend_enable = true;
        return state;
    }

    // Writes nothing. The transparent pass binds the motion-vector target so its
    // multisampled contents are resolved, but that image belongs to the opaque pass and a
    // blended draw must not add to it.
    static ColorAttachmentState untouched()
    {
        ColorAttachmentState state;
        state.write_mask = 0;
        return state;
    }

    // Blends colour but leaves the destination alpha alone. The HDR target's alpha
    // carries the transparent coverage the temporal pass reads, so a draw that blended
    // alpha into it would report the blended image's opacity rather than the coverage.
    static ColorAttachmentState alpha_blend_color_only()
    {
        ColorAttachmentState state = alpha_blend();
        state.write_mask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
        return state;
    }
};

// Everything a graphics pipeline is created from.
//
// This replaced a 14-argument create() whose two bools (depthTest, blend) each meant
// several things at once: depthTest set the write mask as well as the test, and blend
// both enabled blending on *every* attachment and silently switched culling off. The
// deferred path needs the pieces separately -- a lighting pass reads depth without
// writing it, the G-Buffer pass has no blending at all, and the transparent pass blends
// exactly one of its targets -- so they are named one by one here.
struct GraphicsPipelineDesc
{
    const std::vector<uint32_t>* vertex_shader = nullptr;
    const std::vector<uint32_t>* fragment_shader = nullptr;

    VertexLayout vertex_layout;
    std::vector<VkDescriptorSetLayout> set_layouts;
    std::vector<VkPushConstantRange> push_constants;

    // Empty means a pipeline with no colour attachments (depth-only passes).
    std::vector<VkFormat> color_formats;
    // VK_FORMAT_UNDEFINED means no depth attachment.
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;

    bool depth_test = true;
    // Separate from depth_test: the transparent pass must test against the opaque
    // depth without writing to it, and the deferred lighting pass reads it as a
    // texture rather than as an attachment.
    bool depth_write = true;
    VkCompareOp depth_compare = VK_COMPARE_OP_LESS;
    VkCullModeFlags cull_mode = VK_CULL_MODE_BACK_BIT;

    float depth_bias_constant = 0.0f;
    float depth_bias_slope = 0.0f;

    // One entry per colour format; an empty vector means "opaque, write all channels",
    // which is what most of the passes want. A non-empty vector must match
    // color_formats in size, and a mismatch is reported rather than silently padded:
    // padding would leave an attachment with default state the caller did not ask for.
    std::vector<ColorAttachmentState> color_states;
};

// A graphics pipeline built with dynamic rendering (no VkRenderPass).
class Pipeline
{
public:
    static Pipeline create(Context& ctx, const GraphicsPipelineDesc& desc);

    // Convenience wrapper for the passes that need nothing beyond "test and write depth,
    // optionally blend and don't cull". Kept so the existing call sites read the same;
    // new code should fill a GraphicsPipelineDesc instead.
    static Pipeline create(Context& ctx, const std::vector<uint32_t>& vs, const std::vector<uint32_t>& fs,
                           const VertexLayout& vertexLayout, const std::vector<VkDescriptorSetLayout>& set_layouts,
                           const VkPushConstantRange* pushConstants, uint32_t pcCount,
                           const std::vector<VkFormat>& colorFormats, VkFormat depth_format,
                           VkSampleCountFlagBits samples, float depthBiasConstant = 0.0f, float depthBiasSlope = 0.0f,
                           bool depthTest = true, bool blend = false);

    static Pipeline create_compute(Context& ctx, const std::vector<uint32_t>& cs,
                                   const std::vector<VkDescriptorSetLayout>& set_layouts,
                                   const VkPushConstantRange* pushConstants = nullptr, uint32_t pcCount = 0);

    void destroy(VkDevice device);
    bool valid() const { return pipeline_ != VK_NULL_HANDLE; }

    VkPipeline pipeline() const { return pipeline_; }
    VkPipelineLayout layout() const { return layout_; }

private:
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
};

} // namespace vkengine
