#pragma once

#include <shaderc/shaderc.hpp>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_map>

namespace vkengine
{

// Resolves `#include "..."` in GLSL sources against the shader directory.
//
// Header-only and free of engine dependencies on purpose: the build-time validation tool
// compiles the same sources with its own shaderc setup and must resolve the same includes,
// and a shared include that only one of them understood would let a shader pass CI and
// fail at runtime.
//
// It also accumulates the text of every file it resolves. That is what lets the caller
// fold includes into its SPIR-V cache key: keying the cache on the including source alone
// would keep serving binaries built from an older version of a shared header, which looks
// exactly like "I edited the shader and nothing changed".
class ShaderIncluder : public shaderc::CompileOptions::IncluderInterface
{
public:
    explicit ShaderIncluder(std::filesystem::path shader_dir) : shader_dir_(std::move(shader_dir)) {}

    shaderc_include_result* GetInclude(const char* requested_source, shaderc_include_type,
                                       const char* requesting_source, size_t) override
    {
        const std::filesystem::path path = shader_dir_ / requested_source;
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            missing_ = std::string(requesting_source) + ": cannot open included shader '" + path.string() + "'";
            return nullptr;
        }
        std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};

        auto* result = new shaderc_include_result();
        auto* name = new std::string(requested_source);
        auto* content = new std::string(std::move(source));
        included_ += *content; // every resolved include, for the caller's cache key
        result->source_name = name->data();
        result->source_name_length = name->size();
        result->content = content->data();
        result->content_length = content->size();
        result->user_data = new std::pair<std::string*, std::string*>(name, content);
        return result;
    }

    void ReleaseInclude(shaderc_include_result* data) override
    {
        if (data == nullptr)
        {
            return;
        }
        if (data->user_data != nullptr)
        {
            auto* pair = static_cast<std::pair<std::string*, std::string*>*>(data->user_data);
            delete pair->first;
            delete pair->second;
            delete pair;
        }
        delete data;
    }

    // Concatenated text of every include resolved so far. Order-dependent, which is fine:
    // it is only ever used as cache-key material, not as source.
    const std::string& included_content() const { return included_; }
    // Non-empty when the last GetInclude failed; shaderc reports the failure itself too,
    // but this names the file.
    const std::string& error() const { return missing_; }

private:
    std::filesystem::path shader_dir_;
    std::string included_;
    std::string missing_;
};

} // namespace vkengine
