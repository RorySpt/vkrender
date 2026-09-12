// The ground truth for the occlusion decisions, as a test: the frame rendered *with* the
// decisions and the frame rendered without them must be identical, texel by texel, in the depth
// buffer and in the shadow map.
//
// This is the assertion the whole late-decision design is verified by (docs/scene_architecture.md
// stages 7 and 8): a rejection is a claim that drawing the instance could not have changed a
// single depth value under its rectangle, so a rendering difference is a rejection that was
// wrong. It is a much stronger check than looking at the picture, and it is the only one that
// stays honest when the culling changes by tens of thousands of instances per frame.
//
// The comparison is only meaningful because VKENGINE_FIXED_TIMESTEP makes the scene's motion
// follow the frame counter: without it two runs of the same command render different scenes
// whenever their frame rates differ, which is exactly what turning the culling on causes.
//
// Four configurations, each rendered twice (decisions on, decisions off):
//
//   frozen-still    nothing moves, so any difference is unambiguously a defect
//   frozen-orbit    instances frozen, camera moving: the case the certificate cannot cover,
//                   because the decision was made from a depth buffer the camera has since left
//   moving-orbit    instances and camera both moving
//   guard-firing    as moving-orbit, but with the certified sphere reduced to the instance's
//                   current radius, so the cull pass withholds thousands of decisions it would
//                   otherwise apply. The withheld ones are drawn, which is the conservative
//                   direction -- this configuration is what proves that direction is taken.
//
// Plus a sensitivity control: the same frame at 1000 instances against the 50000-instance one,
// which must differ. Without it, "0 differing texels" would be equally consistent with a
// comparison that cannot fail.
//
// Usage: test_cull_ground_truth <path-to-vkengine>

#include "engine_run.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

using vkengine::test::kSkipReturnCode;
using vkengine::test::Run;

int failures = 0;

void check(bool condition, const std::string& what)
{
    if (!condition)
    {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

struct Image
{
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels; // RGBA, as the engine's dumps are written
    std::string error;
};

Image load(const std::filesystem::path& path)
{
    Image image;
    int channels = 0;
    unsigned char* data = stbi_load(path.string().c_str(), &image.width, &image.height, &channels, 4);
    if (data == nullptr)
    {
        image.error = stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown";
        return image;
    }
    image.pixels.assign(data, data + static_cast<size_t>(image.width) * image.height * 4u);
    stbi_image_free(data);
    return image;
}

struct Config
{
    const char* name;
    const char* stress;
    bool freeze;
    const char* orbit; // nullptr = camera still
    const char* motion_margin; // nullptr = the default
};

const Config kConfigs[] = {
    {"frozen-still", "50000", true, nullptr, nullptr},
    {"frozen-orbit", "50000", true, "0.004", nullptr},
    {"moving-orbit", "50000", false, "0.02", nullptr},
    {"guard-firing", "50000", false, "0.02", "0"},
};

// One rendering of one configuration, with the dumps it produced.
struct Render
{
    bool ok = false;
    bool skip = false;
    Image depth;
    Image shadow;
};

Render render(const std::string& binary, const Config& config, bool decisions, const std::filesystem::path& work)
{
    vkengine::test::clear_engine_env();
    vkengine::test::set_env("VKENGINE_FIXED_TIMESTEP", "0.0166667");
    if (config.freeze)
    {
        vkengine::test::set_env("VKENGINE_FREEZE_MOTION", "1");
        vkengine::test::set_env("VKENGINE_NO_JITTER", "1");
    }
    if (config.orbit != nullptr)
    {
        vkengine::test::set_env("VKENGINE_DIAG_ORBIT", config.orbit);
    }
    if (config.motion_margin != nullptr)
    {
        vkengine::test::set_env("VKENGINE_HIZ_MOTION_MARGIN", config.motion_margin);
    }
    if (!decisions)
    {
        vkengine::test::set_env("VKENGINE_NO_HIZ", "1");
    }

    const std::string tag = std::string(config.name) + (decisions ? "-on" : "-off");
    const std::filesystem::path depth = work / (tag + "_depth.png");
    const std::filesystem::path shadow = work / (tag + "_shadow.png");
    const std::vector<std::string> args = {"--smoke-test", "--stress",     config.stress,       "--frames",     "20",
                                           "--dump-depth", depth.string(), "--dump-shadow-map", shadow.string()};

    Render out;
    const Run run = vkengine::test::run_engine(binary, args, work / (tag + ".log"));
    if (!run.verdict_passed)
    {
        if (vkengine::test::is_environment_skip(run))
        {
            std::printf("SKIP: the engine did not start (exit %d)\n", run.exit_code);
            out.skip = true;
            return out;
        }
        std::printf("FAIL: %s rendered no passing verdict (exit %d):\n%s\n", tag.c_str(), run.exit_code,
                    run.output.c_str());
        ++failures;
        return out;
    }

    out.depth = load(depth);
    out.shadow = load(shadow);
    out.ok = out.depth.error.empty() && out.shadow.error.empty();
    if (!out.ok)
    {
        std::printf("FAIL: %s: cannot read the dumps (depth: %s, shadow: %s)\n", tag.c_str(), out.depth.error.c_str(),
                    out.shadow.error.c_str());
        ++failures;
    }
    return out;
}

// Difference count between two dumps, with the invariants that make the number meaningful: the
// same size, and non-empty.
long long compare(const std::string& what, const Image& reference, const Image& test)
{
    check(reference.width == test.width && reference.height == test.height,
          what + ": the two dumps have the same size");
    if (reference.width != test.width || reference.height != test.height)
    {
        return -1;
    }
    if (reference.pixels.size() != test.pixels.size())
    {
        check(false, what + ": the two dumps have the same byte count");
        return -1;
    }
    long long differing = 0;
    for (size_t i = 0; i < reference.pixels.size(); ++i)
    {
        differing += reference.pixels[i] != test.pixels[i] ? 1 : 0;
    }
    const long long texels = static_cast<long long>(reference.width) * reference.height;
    std::printf("  %s: %lld texels, %lld differing bytes\n", what.c_str(), texels, differing);
    return differing;
}

// The dumps are tens of megabytes each; four configurations would otherwise leave a few hundred
// megabytes of PNGs in the temporary directory.
void remove_dumps(const std::filesystem::path& work, const char* name)
{
    std::error_code ignored;
    for (const char* suffix :
         {"-on_depth.png", "-off_depth.png", "-on_shadow.png", "-off_shadow.png", "-on.log", "-off.log"})
    {
        std::filesystem::remove(work / (std::string(name) + suffix), ignored);
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: %s <path-to-vkengine>\n", argv[0]);
        return 2;
    }
    const std::string binary = argv[1];
    if (!std::filesystem::exists(binary))
    {
        std::printf("SKIP: no engine binary at '%s'\n", binary.c_str());
        return kSkipReturnCode;
    }

    const std::filesystem::path work = std::filesystem::temp_directory_path() / "vkengine_ground_truth";
    std::error_code ignored;
    std::filesystem::create_directories(work, ignored);

    for (const Config& config : kConfigs)
    {
        std::printf("%s:\n", config.name);
        const Render on = render(binary, config, true, work);
        if (on.skip)
        {
            return kSkipReturnCode;
        }
        const Render off = render(binary, config, false, work);
        if (off.skip)
        {
            return kSkipReturnCode;
        }
        if (!on.ok || !off.ok)
        {
            continue; // already reported
        }
        check(compare("depth", on.depth, off.depth) == 0,
              std::string(config.name) + ": the decisions changed no depth texel");
        check(compare("shadow", on.shadow, off.shadow) == 0,
              std::string(config.name) + ": the decisions changed no shadow texel");
        remove_dumps(work, config.name);
    }

    // Sensitivity: a comparison that cannot fail proves nothing. The same frame at a tenth of
    // the instances must differ, in both dumps.
    {
        const Config small{"sensitivity-1000", "1000", false, "0.02", nullptr};
        std::printf("%s:\n", small.name);
        const Render big = render(binary, kConfigs[2], true, work); // 50000, moving, decisions on
        const Render few = render(binary, small, true, work);
        if (big.skip || few.skip)
        {
            return kSkipReturnCode;
        }
        if (big.ok && few.ok)
        {
            check(compare("depth", big.depth, few.depth) > 0, "50000 against 1000 instances differs in depth");
            check(compare("shadow", big.shadow, few.shadow) > 0, "50000 against 1000 instances differs in shadow");
        }
        remove_dumps(work, "sensitivity-1000");
        remove_dumps(work, kConfigs[2].name);
    }

    std::printf("ground_truth: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
