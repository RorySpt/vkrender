#include "backend/pipeline.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <shaderc/shaderc.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>

namespace vkengine
{

std::vector<uint32_t> compile_glsl(const std::string& source, VkShaderStageFlagBits stage, const char* filename)
{
    // Deterministic FNV-1a hash of the GLSL source: shaderc output for identical
    // source+options is byte-identical, so this is a safe cache key. Hot-reload
    // edits change the source -> new hash -> recompile + refresh the cache.
    uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : source)
    {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    std::ostringstream cache_name;
    cache_name << "v1-" << std::hex << hash << ".spv";
    std::filesystem::path cache_path = std::filesystem::path(VKENGINE_SHADER_CACHE_DIR) / cache_name.str();

    // Hit: read the cached SPIR-V verbatim and skip the (slow) shaderc compile.
    std::ifstream cached(cache_path, std::ios::binary);
    std::vector<uint32_t> cached_spirv;
    if (cached)
    {
        cached.seekg(0, std::ios::end);
        std::streamsize bytes = cached.tellg();
        cached.seekg(0, std::ios::beg);
        if (bytes > 0 && bytes % sizeof(uint32_t) == 0)
        {
            cached_spirv.resize(static_cast<std::size_t>(bytes) / sizeof(uint32_t));
            cached.read(reinterpret_cast<char*>(cached_spirv.data()), bytes);
        }
    }
    if (!cached_spirv.empty())
    {
        spdlog::info("shader cache hit: {}", cache_name.str());
        return cached_spirv;
    }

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
    std::vector<uint32_t> spirv(result.cbegin(), result.cend());

    // Write the cache for the next launch. Best-effort: failure just means the
    // next launch recompiles.
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(VKENGINE_SHADER_CACHE_DIR), ec);
    std::ofstream out(cache_path, std::ios::binary);
    if (out)
        out.write(reinterpret_cast<const char*>(spirv.data()), static_cast<std::streamsize>(spirv.size() * sizeof(uint32_t)));
    else
        spdlog::warn("shader cache write failed: {}", cache_path.string());
    return spirv;
}

std::string load_shader_file(const char* filename)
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
                          const VertexLayout& vertexLayout, const std::vector<VkDescriptorSetLayout>& set_layouts,
                          const VkPushConstantRange* pushConstants, uint32_t pcCount,
                          const std::vector<VkFormat>& colorFormats, VkFormat depth_format,
                          VkSampleCountFlagBits samples, float depthBiasConstant, float depthBiasSlope, bool depthTest,
                          bool blend)
{
    VkDevice device = ctx.device();
    Pipeline result;

    auto create_module = [&](const std::vector<uint32_t>& spirv)
    {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = spirv.size() * sizeof(uint32_t);
        ci.pCode = spirv.data();
        VkShaderModule module = VK_NULL_HANDLE;
        vkCreateShaderModule(device, &ci, nullptr, &module);
        return module;
    };

    VkShaderModule vs_module = create_module(vs);
    VkShaderModule fs_module = create_module(fs);

    VkPipelineShaderStageCreateInfo stages[2] = {shader_stage_ci(VK_SHADER_STAGE_VERTEX_BIT, vs_module),
                                                 shader_stage_ci(VK_SHADER_STAGE_FRAGMENT_BIT, fs_module)};

    VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex_input.vertexBindingDescriptionCount = static_cast<uint32_t>(vertexLayout.bindings.size());
    vertex_input.pVertexBindingDescriptions = vertexLayout.bindings.data();
    vertex_input.vertexAttributeDescriptionCount = static_cast<uint32_t>(vertexLayout.attributes.size());
    vertex_input.pVertexAttributeDescriptions = vertexLayout.attributes.data();

    VkPipelineInputAssemblyStateCreateInfo input_assembly = input_assembly_ci();
    VkPipelineViewportStateCreateInfo viewport_state = viewport_state_ci();
    VkPipelineRasterizationStateCreateInfo rasterization = raster_ci(VK_CULL_MODE_NONE);
    rasterization.depthBiasEnable = (depthBiasConstant != 0.0f || depthBiasSlope != 0.0f) ? VK_TRUE : VK_FALSE;
    rasterization.depthBiasConstantFactor = depthBiasConstant;
    rasterization.depthBiasSlopeFactor = depthBiasSlope;
    VkPipelineMultisampleStateCreateInfo multisample = multisample_ci(samples);
    VkPipelineDepthStencilStateCreateInfo depth_stencil =
        depth_stencil_ci(depth_format != VK_FORMAT_UNDEFINED && depthTest);
    // One blend attachment state per color attachment. alpha-blended pipelines
    // (Set blend) use source-alpha over destination for the color pass.
    std::vector<VkPipelineColorBlendAttachmentState> blend_attachments;
    if (!colorFormats.empty())
    {
        blend_attachments.assign(colorFormats.size(), color_blend_attachment_ci());
        if (blend)
        {
            for (VkPipelineColorBlendAttachmentState& a : blend_attachments)
            {
                a.blendEnable = VK_TRUE;
                a.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                a.colorBlendOp = VK_BLEND_OP_ADD;
                a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                a.alphaBlendOp = VK_BLEND_OP_ADD;
            }
        }
    }
    VkPipelineColorBlendStateCreateInfo color_blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    color_blend.attachmentCount = static_cast<uint32_t>(blend_attachments.size());
    color_blend.pAttachments = blend_attachments.empty() ? nullptr : blend_attachments.data();
    VkPipelineDynamicStateCreateInfo dynamic_state = dynamic_state_ci();

    VkPipelineLayoutCreateInfo layout_ci =
        pipeline_layout_ci(set_layouts.data(), static_cast<uint32_t>(set_layouts.size()), pushConstants, pcCount);
    vkCreatePipelineLayout(device, &layout_ci, nullptr, &result.layout_);

    VkPipelineRenderingCreateInfo rendering_info{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering_info.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size());
    rendering_info.pColorAttachmentFormats = colorFormats.data();
    rendering_info.depthAttachmentFormat = depth_format;
    rendering_info.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;

    VkGraphicsPipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline_ci.pNext = &rendering_info;
    pipeline_ci.stageCount = 2;
    pipeline_ci.pStages = stages;
    pipeline_ci.pVertexInputState = &vertex_input;
    pipeline_ci.pInputAssemblyState = &input_assembly;
    pipeline_ci.pViewportState = &viewport_state;
    pipeline_ci.pRasterizationState = &rasterization;
    pipeline_ci.pMultisampleState = &multisample;
    pipeline_ci.pDepthStencilState = &depth_stencil;
    pipeline_ci.pColorBlendState = &color_blend;
    pipeline_ci.pDynamicState = &dynamic_state;
    pipeline_ci.layout = result.layout_;

    VkResult vk_result =
        vkCreateGraphicsPipelines(device, ctx.pipeline_cache(), 1, &pipeline_ci, nullptr, &result.pipeline_);
    if (vk_result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateGraphicsPipelines failed: {}", static_cast<int>(vk_result));
    }

    vkDestroyShaderModule(device, fs_module, nullptr);
    vkDestroyShaderModule(device, vs_module, nullptr);
    return result;
}

void Pipeline::destroy(VkDevice device)
{
    if (pipeline_)
    {
        vkDestroyPipeline(device, pipeline_, nullptr);
        pipeline_ = VK_NULL_HANDLE;
    }
    if (layout_)
    {
        vkDestroyPipelineLayout(device, layout_, nullptr);
        layout_ = VK_NULL_HANDLE;
    }
}

Pipeline Pipeline::create_compute(Context& ctx, const std::vector<uint32_t>& cs,
                                  const std::vector<VkDescriptorSetLayout>& set_layouts,
                                  const VkPushConstantRange* pushConstants, uint32_t pcCount)
{
    VkDevice device = ctx.device();
    Pipeline result;

    VkShaderModuleCreateInfo module_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_ci.codeSize = cs.size() * sizeof(uint32_t);
    module_ci.pCode = cs.data();
    VkShaderModule module = VK_NULL_HANDLE;
    vkCreateShaderModule(device, &module_ci, nullptr, &module);

    VkPipelineShaderStageCreateInfo stage = shader_stage_ci(VK_SHADER_STAGE_COMPUTE_BIT, module);
    VkPipelineLayoutCreateInfo layout_ci =
        pipeline_layout_ci(set_layouts.data(), static_cast<uint32_t>(set_layouts.size()), pushConstants, pcCount);
    vkCreatePipelineLayout(device, &layout_ci, nullptr, &result.layout_);

    VkComputePipelineCreateInfo compute_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    compute_ci.stage = stage;
    compute_ci.layout = result.layout_;
    VkResult vk_result =
        vkCreateComputePipelines(device, ctx.pipeline_cache(), 1, &compute_ci, nullptr, &result.pipeline_);
    if (vk_result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateComputePipelines failed: {}", static_cast<int>(vk_result));
    }
    vkDestroyShaderModule(device, module, nullptr);
    return result;
}

} // namespace vkengine
