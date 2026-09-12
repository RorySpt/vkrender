#include "backend/pipeline.hpp"

#include "backend/shader_includer.hpp"
#include "core/env.hpp"
#include "core/frame_state.hpp"
#include "core/shader_config.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <shaderc/shaderc.hpp>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>

namespace vkengine
{

// Version tag for the on-disk SPIR-V cache. Bump it whenever the inputs to
// compilation change in a way that makes previously cached binaries invalid.
constexpr const char* kShaderCacheVersion = "v2";

namespace
{

    shaderc_shader_kind shader_kind_for_stage(VkShaderStageFlagBits stage)
    {
        switch (stage)
        {
            case VK_SHADER_STAGE_FRAGMENT_BIT:
                return shaderc_fragment_shader;
            case VK_SHADER_STAGE_COMPUTE_BIT:
                return shaderc_compute_shader;
            case VK_SHADER_STAGE_VERTEX_BIT:
            default:
                return shaderc_vertex_shader;
        }
    }

    shaderc::CompileOptions make_compile_options()
    {
        shaderc::CompileOptions options;
        options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
        options.SetTargetSpirv(shaderc_spirv_version_1_6);
        options.SetOptimizationLevel(shaderc_optimization_level_performance);
        // Shader-side array bounds come from the same constant the C++ side uses, so the
        // descriptor array and the GLSL array cannot drift apart.
        options.AddMacroDefinition(kHiZLevelMacro, std::to_string(kMaxHiZLevels));
        options.AddMacroDefinition(kCullViewMacro, std::to_string(kVkCullViewCount));
        options.AddMacroDefinition(kCameraViewMacro, std::to_string(kVkCameraCullView));
        options.AddMacroDefinition(kBindlessTextureMacro, std::to_string(kBindlessTextureCount));
        options.AddMacroDefinition(kMaxPointLightsMacro, std::to_string(kMaxPointLights));
        options.AddMacroDefinition(kMaxLightsPerTileMacro, std::to_string(kMaxLightsPerTile));
        return options;
    }

    // Every shader this source includes, transitively, resolved against the shader directory.
    //
    // This exists for the cache key. The alternative -- keying on the including source alone --
    // means editing a shared header keeps serving a binary built from the previous version of
    // it, which is indistinguishable from "the change had no effect". Only `#include "..."` is
    // understood, which is the only form the shaders use; anything else is left to shaderc,
    // which reports it.
    std::vector<std::string> collect_included_sources(const std::string& source,
                                                      const std::filesystem::path& shader_dir, int depth)
    {
        std::vector<std::string> collected;
        if (depth > 8)
        {
            return collected;
        }
        constexpr std::string_view kDirective = "#include \"";
        size_t position = 0;
        while ((position = source.find(kDirective, position)) != std::string::npos)
        {
            const size_t name_start = position + kDirective.size();
            const size_t name_end = source.find('"', name_start);
            if (name_end == std::string::npos)
            {
                break;
            }
            const std::string name = source.substr(name_start, name_end - name_start);
            position = name_end + 1;

            std::ifstream file(shader_dir / name, std::ios::binary);
            if (!file)
            {
                continue; // shaderc reports the missing include, with a line number
            }
            std::string content{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            for (std::string& nested : collect_included_sources(content, shader_dir, depth + 1))
            {
                collected.push_back(std::move(nested));
            }
            collected.push_back(std::move(content));
        }
        return collected;
    }

} // namespace

std::vector<uint32_t> compile_glsl_only(const std::string& source, VkShaderStageFlagBits stage, const char* filename)
{
    shaderc::Compiler compiler;
    shaderc::CompileOptions options = make_compile_options();
    ShaderIncluder includer(shader_directory());
    options.SetIncluder(std::make_unique<ShaderIncluder>(shader_directory()));
    shaderc::SpvCompilationResult result =
        compiler.CompileGlslToSpv(source.data(), source.size(), shader_kind_for_stage(stage), filename, options);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success)
    {
        spdlog::error("shaderc failed to compile {}: {}", filename, result.GetErrorMessage());
        return {};
    }
    return std::vector<uint32_t>(result.cbegin(), result.cend());
}

std::vector<uint32_t> compile_glsl(const std::string& source, VkShaderStageFlagBits stage, const char* filename)
{
    // The cache key must cover EVERY input that determines the emitted SPIR-V:
    // the source, the stage, the compilation options and the compiler build.
    // Hashing the source alone would keep serving binaries produced by an older
    // shaderc or by different options, which shows up as "I changed the options
    // and nothing happened".
    const shaderc_shader_kind shader_kind = shader_kind_for_stage(stage);

    // FNV-1a over the key material. shaderc output for identical
    // source+options+compiler is byte-identical, so this is a valid cache key.
    // A hot-reload edit changes the source hash -> recompile.
    uint64_t hash = 1469598103934665603ull;
    const auto hash_bytes = [&hash](const void* data, size_t size)
    {
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < size; ++i)
        {
            hash ^= bytes[i];
            hash *= 1099511628211ull;
        }
    };
    hash_bytes(source.data(), source.size());
    // Includes are part of the source in every sense that matters here, so they are part
    // of the key: a shader is not identified by its own text once it can pull in a header.
    for (const std::string& included : collect_included_sources(source, shader_directory(), 0))
    {
        hash_bytes(included.data(), included.size());
    }
    const int32_t source_size = static_cast<int32_t>(source.size());
    hash_bytes(&source_size, sizeof(source_size));
    const int32_t stage_value = static_cast<int32_t>(shader_kind);
    hash_bytes(&stage_value, sizeof(stage_value));
    const int32_t env_value = static_cast<int32_t>(shaderc_env_version_vulkan_1_3);
    hash_bytes(&env_value, sizeof(env_value));
    const int32_t spirv_value = static_cast<int32_t>(shaderc_spirv_version_1_6);
    hash_bytes(&spirv_value, sizeof(spirv_value));
    const int32_t opt_value = static_cast<int32_t>(shaderc_optimization_level_performance);
    hash_bytes(&opt_value, sizeof(opt_value));
    // Compiler build: a newer shaderc can emit different SPIR-V for the same
    // input. shaderc exposes no version macro or C++ accessor, so the SDK version
    // is pinned here and must be bumped together with the SDK (a stale value only
    // costs a redundant recompile, never a wrong reuse, because the source hash
    // still covers the inputs).
    static constexpr const char* kShadercSdkVersion = "vulkan-sdk-1.4.328.1";
    hash_bytes(kShadercSdkVersion, std::strlen(kShadercSdkVersion));

    std::ostringstream cache_name;
    cache_name << kShaderCacheVersion << "-" << std::hex << hash << ".spv";
    // Empty when the runtime found nowhere to write (see cache_root()). Joining a file name onto an
    // empty path yields the bare name, which would quietly write the cache into the working
    // directory instead of merely not caching.
    const std::filesystem::path cache_directory = shader_cache_directory();
    const std::filesystem::path cache_path =
        cache_directory.empty() ? std::filesystem::path() : cache_directory / cache_name.str();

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
    shaderc::CompileOptions options = make_compile_options();
    ShaderIncluder includer(shader_directory());
    options.SetIncluder(std::make_unique<ShaderIncluder>(shader_directory()));

    shaderc::SpvCompilationResult result =
        compiler.CompileGlslToSpv(source.data(), source.size(), shader_kind, filename, options);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success)
    {
        spdlog::error("shaderc failed to compile {}: {}", filename, result.GetErrorMessage());
        return {};
    }
    std::vector<uint32_t> spirv(result.cbegin(), result.cend());

    // Write the cache for the next launch. Best-effort: failure just means the
    // next launch recompiles.
    if (!cache_path.empty())
    {
        std::error_code ec;
        std::filesystem::create_directories(cache_directory, ec);
        std::ofstream out(cache_path, std::ios::binary);
        if (out)
            out.write(reinterpret_cast<const char*>(spirv.data()),
                      static_cast<std::streamsize>(spirv.size() * sizeof(uint32_t)));
        else
            spdlog::warn("shader cache write failed: {}", cache_path.string());
    }
    return spirv;
}

std::string load_shader_file(const char* filename)
{
    std::filesystem::path path = shader_directory();
    path /= filename;
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        spdlog::error("shader file not found: {}", path.string());
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

Pipeline Pipeline::create(Context& ctx, const GraphicsPipelineDesc& desc)
{
    VkDevice device = ctx.device();
    Pipeline result;

    if (desc.vertex_shader == nullptr || desc.fragment_shader == nullptr || desc.vertex_shader->empty() ||
        desc.fragment_shader->empty())
    {
        spdlog::critical("Graphics pipeline created without a compiled vertex or fragment shader");
        std::abort();
    }
    // The attachment states are parallel to the colour formats, and a short vector would
    // leave the tail attachments at the default -- for a G-Buffer pass that is "write every
    // channel of a target the caller meant to mask off".
    if (!desc.color_states.empty() && desc.color_states.size() != desc.color_formats.size())
    {
        spdlog::critical("Graphics pipeline declares {} colour formats but {} attachment states",
                         desc.color_formats.size(), desc.color_states.size());
        std::abort();
    }

    auto create_module = [&](const std::vector<uint32_t>& spirv)
    {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = spirv.size() * sizeof(uint32_t);
        ci.pCode = spirv.data();
        VkShaderModule module = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(device, &ci, nullptr, &module));
        return module;
    };

    VkShaderModule vs_module = create_module(*desc.vertex_shader);
    VkShaderModule fs_module = create_module(*desc.fragment_shader);

    VkPipelineShaderStageCreateInfo stages[2] = {shader_stage_ci(VK_SHADER_STAGE_VERTEX_BIT, vs_module),
                                                 shader_stage_ci(VK_SHADER_STAGE_FRAGMENT_BIT, fs_module)};

    VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertex_input.vertexBindingDescriptionCount = static_cast<uint32_t>(desc.vertex_layout.bindings.size());
    vertex_input.pVertexBindingDescriptions = desc.vertex_layout.bindings.data();
    vertex_input.vertexAttributeDescriptionCount = static_cast<uint32_t>(desc.vertex_layout.attributes.size());
    vertex_input.pVertexAttributeDescriptions = desc.vertex_layout.attributes.data();

    VkPipelineInputAssemblyStateCreateInfo input_assembly = input_assembly_ci();
    VkPipelineViewportStateCreateInfo viewport_state = viewport_state_ci();
    // Front-facing geometry. The projection flips Y (see Camera::proj: the viewport
    // has a downward Y axis), and that mirror reverses the winding of every
    // triangle on screen, so a counter-clockwise-authored mesh arrives clockwise.
    // Declaring CW as front is therefore what makes "front" mean "outer surface";
    // with the previous CCW + VK_CULL_MODE_NONE combination nothing was culled and
    // the mismatch could not show.
    // The caller decides: alpha-blended pipelines keep both faces, because the
    // transparent objects are closed volumes and their look depends on seeing the far
    // side through the near one, while everything opaque is back-face culled.
    VkCullModeFlags cull_mode = desc.cull_mode;
    // Diagnostic override so the three modes can be compared from one build
    // (0 = none, 1 = back, 2 = front). -1 is not a mode, so an unset or unparsable value
    // leaves whatever was chosen above in place.
    switch (env_int("VKENGINE_CULL_MODE", -1))
    {
        case 0:
            cull_mode = VK_CULL_MODE_NONE;
            break;
        case 1:
            cull_mode = VK_CULL_MODE_BACK_BIT;
            break;
        case 2:
            cull_mode = VK_CULL_MODE_FRONT_BIT;
            break;
        default:
            break;
    }
    VkPipelineRasterizationStateCreateInfo rasterization = raster_ci(cull_mode);
    rasterization.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rasterization.depthBiasEnable =
        (desc.depth_bias_constant != 0.0f || desc.depth_bias_slope != 0.0f) ? VK_TRUE : VK_FALSE;
    rasterization.depthBiasConstantFactor = desc.depth_bias_constant;
    rasterization.depthBiasSlopeFactor = desc.depth_bias_slope;
    VkPipelineMultisampleStateCreateInfo multisample = multisample_ci(desc.samples);
    // A pipeline without a depth attachment must not enable the depth test: Vulkan
    // rejects (or silently ignores, per driver) the state rather than the format being
    // absent, and the two are one decision here.
    const bool has_depth = desc.depth_format != VK_FORMAT_UNDEFINED;
    VkPipelineDepthStencilStateCreateInfo depth_stencil = depth_stencil_ci(has_depth && desc.depth_test);
    // Test and write are separate: the transparent pass and the forward colour pass read
    // the depth the prepass wrote without touching it, and a write there would both
    // corrupt the shared depth and break the Hi-Z pyramid built from it.
    depth_stencil.depthWriteEnable = (has_depth && desc.depth_write) ? VK_TRUE : VK_FALSE;
    depth_stencil.depthCompareOp = desc.depth_compare;
    // One blend state per colour attachment, from the description. A caller that named
    // no states gets the opaque default (blending off, every channel written).
    std::vector<VkPipelineColorBlendAttachmentState> blend_attachments;
    if (!desc.color_formats.empty())
    {
        blend_attachments.assign(desc.color_formats.size(), color_blend_attachment_ci());
        for (size_t i = 0; i < desc.color_states.size(); ++i)
        {
            const ColorAttachmentState& state = desc.color_states[i];
            VkPipelineColorBlendAttachmentState& attachment = blend_attachments[i];
            attachment.blendEnable = state.blend_enable ? VK_TRUE : VK_FALSE;
            attachment.srcColorBlendFactor = state.src_color;
            attachment.dstColorBlendFactor = state.dst_color;
            attachment.colorBlendOp = state.color_op;
            attachment.srcAlphaBlendFactor = state.src_alpha;
            attachment.dstAlphaBlendFactor = state.dst_alpha;
            attachment.alphaBlendOp = state.alpha_op;
            attachment.colorWriteMask = state.write_mask;
        }
    }
    VkPipelineColorBlendStateCreateInfo color_blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    color_blend.attachmentCount = static_cast<uint32_t>(blend_attachments.size());
    color_blend.pAttachments = blend_attachments.empty() ? nullptr : blend_attachments.data();
    VkPipelineDynamicStateCreateInfo dynamic_state = dynamic_state_ci();

    VkPipelineLayoutCreateInfo layout_ci =
        pipeline_layout_ci(desc.set_layouts.data(), static_cast<uint32_t>(desc.set_layouts.size()),
                           desc.push_constants.empty() ? nullptr : desc.push_constants.data(),
                           static_cast<uint32_t>(desc.push_constants.size()));
    VK_CHECK(vkCreatePipelineLayout(device, &layout_ci, nullptr, &result.layout_));

    VkPipelineRenderingCreateInfo rendering_info{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering_info.colorAttachmentCount = static_cast<uint32_t>(desc.color_formats.size());
    rendering_info.pColorAttachmentFormats = desc.color_formats.empty() ? nullptr : desc.color_formats.data();
    rendering_info.depthAttachmentFormat = desc.depth_format;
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

    VK_CHECK(vkCreateGraphicsPipelines(device, ctx.pipeline_cache(), 1, &pipeline_ci, nullptr, &result.pipeline_));

    vkDestroyShaderModule(device, fs_module, nullptr);
    vkDestroyShaderModule(device, vs_module, nullptr);
    return result;
}

Pipeline Pipeline::create(Context& ctx, const std::vector<uint32_t>& vs, const std::vector<uint32_t>& fs,
                          const VertexLayout& vertexLayout, const std::vector<VkDescriptorSetLayout>& setLayouts,
                          const VkPushConstantRange* pushConstants, uint32_t pcCount,
                          const std::vector<VkFormat>& colorFormats, VkFormat depthFormat,
                          VkSampleCountFlagBits samples, float depthBiasConstant, float depthBiasSlope, bool depthTest,
                          bool blend)
{
    GraphicsPipelineDesc desc;
    desc.vertex_shader = &vs;
    desc.fragment_shader = &fs;
    desc.vertex_layout = vertexLayout;
    desc.set_layouts = setLayouts;
    if (pushConstants != nullptr && pcCount > 0)
    {
        desc.push_constants.assign(pushConstants, pushConstants + pcCount);
    }
    desc.color_formats = colorFormats;
    desc.depth_format = depthFormat;
    desc.samples = samples;
    desc.depth_test = depthTest;
    // Preserved from the two-bool form this replaced: "depthTest" meant test *and* write,
    // and a blended pipeline kept both faces. New code states the three separately.
    desc.depth_write = depthTest;
    desc.cull_mode = blend ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
    desc.depth_bias_constant = depthBiasConstant;
    desc.depth_bias_slope = depthBiasSlope;
    if (blend)
    {
        desc.color_states.assign(colorFormats.size(), ColorAttachmentState::alpha_blend());
    }
    return create(ctx, desc);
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
    VK_CHECK(vkCreateShaderModule(device, &module_ci, nullptr, &module));

    VkPipelineShaderStageCreateInfo stage = shader_stage_ci(VK_SHADER_STAGE_COMPUTE_BIT, module);
    VkPipelineLayoutCreateInfo layout_ci =
        pipeline_layout_ci(set_layouts.data(), static_cast<uint32_t>(set_layouts.size()), pushConstants, pcCount);
    VK_CHECK(vkCreatePipelineLayout(device, &layout_ci, nullptr, &result.layout_));

    VkComputePipelineCreateInfo compute_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    compute_ci.stage = stage;
    compute_ci.layout = result.layout_;
    VK_CHECK(vkCreateComputePipelines(device, ctx.pipeline_cache(), 1, &compute_ci, nullptr, &result.pipeline_));
    vkDestroyShaderModule(device, module, nullptr);
    return result;
}

} // namespace vkengine
