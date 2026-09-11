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

// A graphics pipeline built with dynamic rendering (no VkRenderPass).
class Pipeline
{
public:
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
