#pragma once

#include "core/vk_types.hpp"

#include <string>
#include <vector>

namespace vkengine {

class Context;

// Compiles GLSL source into SPIR-V at runtime via shaderc. Returns an empty
// vector on failure.
std::vector<uint32_t> compileGlsl(const std::string& source, VkShaderStageFlagBits stage,
                                  const char* filename);

// Loads a shader source file from the shader directory baked in at build time.
std::string loadShaderFile(const char* filename);

struct VertexLayout {
  std::vector<VkVertexInputBindingDescription> bindings;
  std::vector<VkVertexInputAttributeDescription> attributes;
};

// A graphics pipeline built with dynamic rendering (no VkRenderPass).
class Pipeline {
public:
  static Pipeline create(Context& ctx, const std::vector<uint32_t>& vs,
                         const std::vector<uint32_t>& fs, const VertexLayout& vertexLayout,
                         const std::vector<VkDescriptorSetLayout>& setLayouts,
                         const VkPushConstantRange* pushConstants, uint32_t pcCount,
                         const std::vector<VkFormat>& colorFormats, VkFormat depthFormat,
                         VkSampleCountFlagBits samples, float depthBiasConstant = 0.0f,
                         float depthBiasSlope = 0.0f, bool depthTest = true);

  static Pipeline createCompute(Context& ctx, const std::vector<uint32_t>& cs,
                                const std::vector<VkDescriptorSetLayout>& setLayouts,
                                const VkPushConstantRange* pushConstants = nullptr,
                                uint32_t pcCount = 0);

  void destroy(VkDevice device);
  bool valid() const { return m_pipeline != VK_NULL_HANDLE; }

  VkPipeline pipeline() const { return m_pipeline; }
  VkPipelineLayout layout() const { return m_layout; }

private:
  VkPipeline m_pipeline = VK_NULL_HANDLE;
  VkPipelineLayout m_layout = VK_NULL_HANDLE;
};

} // namespace vkengine
