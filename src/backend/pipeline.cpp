#include "backend/pipeline.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <shaderc/shaderc.hpp>

#include <filesystem>
#include <fstream>

namespace vkengine
{

std::vector<uint32_t> compileGlsl(const std::string& source, VkShaderStageFlagBits stage, const char* filename)
{
    shaderc::Compiler compiler;
    shaderc::CompileOptions options;
    options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    options.SetTargetSpirv(shaderc_spirv_version_1_6);
    options.SetOptimizationLevel(shaderc_optimization_level_performance);

    shaderc_shader_kind kind = shaderc_vertex_shader;
    if (stage == VK_SHADER_STAGE_VERTEX_BIT)
        kind = shaderc_vertex_shader;
    else if (stage == VK_SHADER_STAGE_FRAGMENT_BIT)
        kind = shaderc_fragment_shader;
    else if (stage == VK_SHADER_STAGE_COMPUTE_BIT)
        kind = shaderc_compute_shader;

    shaderc::SpvCompilationResult result =
        compiler.CompileGlslToSpv(source.data(), source.size(), kind, filename, options);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success)
    {
        spdlog::error("shaderc failed to compile {}: {}", filename, result.GetErrorMessage());
        return {};
    }
    return {result.cbegin(), result.cend()};
}

std::string loadShaderFile(const char* filename)
{
    std::filesystem::path path = VKENGINE_SHADER_DIR;
    path /= filename;
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        spdlog::error("shader file not found: {}", path.string());
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

Pipeline Pipeline::create(Context& ctx, const std::vector<uint32_t>& vs, const std::vector<uint32_t>& fs,
                          const VertexLayout& vertexLayout, const std::vector<VkDescriptorSetLayout>& setLayouts,
                          const VkPushConstantRange* pushConstants, uint32_t pcCount,
                          const std::vector<VkFormat>& colorFormats, VkFormat depthFormat,
                          VkSampleCountFlagBits samples, float depthBiasConstant, float depthBiasSlope, bool depthTest)
{
    VkDevice device = ctx.device();
    Pipeline result;

    auto createModule = [&](const std::vector<uint32_t>& spirv)
    {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = spirv.size() * sizeof(uint32_t);
        ci.pCode = spirv.data();
        VkShaderModule module = VK_NULL_HANDLE;
        vkCreateShaderModule(device, &ci, nullptr, &module);
        return module;
    };

    VkShaderModule vsModule = createModule(vs);
    VkShaderModule fsModule = createModule(fs);

    VkPipelineShaderStageCreateInfo stages[2] = {shaderStageCI(VK_SHADER_STAGE_VERTEX_BIT, vsModule),
                                                 shaderStageCI(VK_SHADER_STAGE_FRAGMENT_BIT, fsModule)};

    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = static_cast<uint32_t>(vertexLayout.bindings.size());
    vertexInput.pVertexBindingDescriptions = vertexLayout.bindings.data();
    vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(vertexLayout.attributes.size());
    vertexInput.pVertexAttributeDescriptions = vertexLayout.attributes.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssembly = inputAssemblyCI();
    VkPipelineViewportStateCreateInfo viewportState = viewportStateCI();
    VkPipelineRasterizationStateCreateInfo rasterization = rasterCI(VK_CULL_MODE_NONE);
    rasterization.depthBiasEnable = (depthBiasConstant != 0.0f || depthBiasSlope != 0.0f) ? VK_TRUE : VK_FALSE;
    rasterization.depthBiasConstantFactor = depthBiasConstant;
    rasterization.depthBiasSlopeFactor = depthBiasSlope;
    VkPipelineMultisampleStateCreateInfo multisample = multisampleCI(samples);
    VkPipelineDepthStencilStateCreateInfo depthStencil =
        depthStencilCI(depthFormat != VK_FORMAT_UNDEFINED && depthTest);
    // One blend attachment state per color attachment (all identical, no blend).
    std::vector<VkPipelineColorBlendAttachmentState> blendAttachments;
    if (!colorFormats.empty())
    {
        blendAttachments.assign(colorFormats.size(), colorBlendAttachmentCI());
    }
    VkPipelineColorBlendStateCreateInfo colorBlend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    colorBlend.attachmentCount = static_cast<uint32_t>(blendAttachments.size());
    colorBlend.pAttachments = blendAttachments.empty() ? nullptr : blendAttachments.data();
    VkPipelineDynamicStateCreateInfo dynamicState = dynamicStateCI();

    VkPipelineLayoutCreateInfo layoutCI =
        pipelineLayoutCI(setLayouts.data(), static_cast<uint32_t>(setLayouts.size()), pushConstants, pcCount);
    vkCreatePipelineLayout(device, &layoutCI, nullptr, &result.m_layout);

    VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    renderingInfo.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size());
    renderingInfo.pColorAttachmentFormats = colorFormats.data();
    renderingInfo.depthAttachmentFormat = depthFormat;
    renderingInfo.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;

    VkGraphicsPipelineCreateInfo pipelineCI{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipelineCI.pNext = &renderingInfo;
    pipelineCI.stageCount = 2;
    pipelineCI.pStages = stages;
    pipelineCI.pVertexInputState = &vertexInput;
    pipelineCI.pInputAssemblyState = &inputAssembly;
    pipelineCI.pViewportState = &viewportState;
    pipelineCI.pRasterizationState = &rasterization;
    pipelineCI.pMultisampleState = &multisample;
    pipelineCI.pDepthStencilState = &depthStencil;
    pipelineCI.pColorBlendState = &colorBlend;
    pipelineCI.pDynamicState = &dynamicState;
    pipelineCI.layout = result.m_layout;

    VkResult vkResult =
        vkCreateGraphicsPipelines(device, ctx.pipelineCache(), 1, &pipelineCI, nullptr, &result.m_pipeline);
    if (vkResult != VK_SUCCESS)
    {
        spdlog::critical("vkCreateGraphicsPipelines failed: {}", static_cast<int>(vkResult));
    }

    vkDestroyShaderModule(device, fsModule, nullptr);
    vkDestroyShaderModule(device, vsModule, nullptr);
    return result;
}

void Pipeline::destroy(VkDevice device)
{
    if (m_pipeline)
    {
        vkDestroyPipeline(device, m_pipeline, nullptr);
        m_pipeline = VK_NULL_HANDLE;
    }
    if (m_layout)
    {
        vkDestroyPipelineLayout(device, m_layout, nullptr);
        m_layout = VK_NULL_HANDLE;
    }
}

Pipeline Pipeline::createCompute(Context& ctx, const std::vector<uint32_t>& cs,
                                 const std::vector<VkDescriptorSetLayout>& setLayouts,
                                 const VkPushConstantRange* pushConstants, uint32_t pcCount)
{
    VkDevice device = ctx.device();
    Pipeline result;

    VkShaderModuleCreateInfo moduleCI{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleCI.codeSize = cs.size() * sizeof(uint32_t);
    moduleCI.pCode = cs.data();
    VkShaderModule module = VK_NULL_HANDLE;
    vkCreateShaderModule(device, &moduleCI, nullptr, &module);

    VkPipelineShaderStageCreateInfo stage = shaderStageCI(VK_SHADER_STAGE_COMPUTE_BIT, module);
    VkPipelineLayoutCreateInfo layoutCI =
        pipelineLayoutCI(setLayouts.data(), static_cast<uint32_t>(setLayouts.size()), pushConstants, pcCount);
    vkCreatePipelineLayout(device, &layoutCI, nullptr, &result.m_layout);

    VkComputePipelineCreateInfo computeCI{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    computeCI.stage = stage;
    computeCI.layout = result.m_layout;
    VkResult vkResult =
        vkCreateComputePipelines(device, ctx.pipelineCache(), 1, &computeCI, nullptr, &result.m_pipeline);
    if (vkResult != VK_SUCCESS)
    {
        spdlog::critical("vkCreateComputePipelines failed: {}", static_cast<int>(vkResult));
    }
    vkDestroyShaderModule(device, module, nullptr);
    return result;
}

} // namespace vkengine
