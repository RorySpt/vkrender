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

// The PNG decoder is compiled into each test binary rather than into a library: two test
// targets use it, and a library for two consumers would need its own warning setup. The
// defines have to precede the first include of the header, which png_dump.hpp makes.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "png_dump.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

using vkengine::test::differing_bytes;
using vkengine::test::Image;
using vkengine::test::kSkipReturnCode;
using vkengine::test::load_image;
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

struct Config
{
    const char* name;
    const char* stress;
    bool freeze;
    const char* orbit; // nullptr = camera still
    const char* motion_margin; // nullptr = the default
    bool no_transparent = false; // leave the transparent list's decisions unapplied
    // Turn on the counter block and read the two culled counts back out of the run, so a
    // comparison that found no difference can be told apart from one where nothing was culled.
    bool counters = false;
    // The recipe for an exact colour comparison: TAA history bypassed (each frame is then a
    // function of that frame alone) and the unsharp mask's motion attenuation pinned (it is
    // driven by the camera's angular speed, which is wall-clock derived). With those two, the
    // frame is reproducible texel for texel on a scene whose surfaces never land on the same
    // depth -- and the stress scene stops doing that below a couple of thousand instances.
    bool pinned = false;
    // Give the cull pass a deterministic draw order (VKENGINE_DETERMINISTIC_ORDER). Without it
    // the order comes from an atomic counter race, so two runs of one configuration differ in a
    // hundred-odd texels and the comparison below could only be a bound. With it the frame is a
    // function of the scene, which is what makes an assertion of *zero* mean something.
    bool deterministic_order = false;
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
    Image color;
    long long opaque_culled = -1; // what the cull pass applied, camera view
    long long transparent_culled = -1; // entries the transparent cull emptied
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
    if (config.no_transparent)
    {
        vkengine::test::set_env("VKENGINE_NO_HIZ_TRANSPARENT", "1");
    }
    if (config.counters)
    {
        vkengine::test::set_env("VKENGINE_CULL_STATS", "1");
    }
    if (config.pinned)
    {
        vkengine::test::set_env("VKENGINE_TAA_FEEDBACK", "0");
        vkengine::test::set_env("VKENGINE_SHARPEN_MOTION", "0");
    }
    if (config.deterministic_order)
    {
        vkengine::test::set_env("VKENGINE_DETERMINISTIC_ORDER", "1");
    }

    const std::string tag = std::string(config.name) + (decisions ? "-on" : "-off");
    const std::filesystem::path depth = work / (tag + "_depth.png");
    const std::filesystem::path shadow = work / (tag + "_shadow.png");
    const std::filesystem::path color = work / (tag + "_color.png");
    const std::vector<std::string> args = {
        "--smoke-test", "--stress",          config.stress,   "--frames",     "20",          "--dump-depth",
        depth.string(), "--dump-shadow-map", shadow.string(), "--dump-color", color.string()};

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

    out.depth = load_image(depth);
    out.shadow = load_image(shadow);
    out.color = load_image(color);
    out.ok = out.depth.error.empty() && out.shadow.error.empty() && out.color.error.empty();
    if (!out.ok)
    {
        std::printf("FAIL: %s: cannot read the dumps (depth: %s, shadow: %s, colour: %s)\n", tag.c_str(),
                    out.depth.error.c_str(), out.shadow.error.c_str(), out.color.error.c_str());
        ++failures;
    }
    if (config.counters)
    {
        out.opaque_culled = vkengine::test::counter(run.output, "STAT_CULL slots", "hiz_rejected");
        out.transparent_culled = vkengine::test::counter(run.output, "STAT_HIZ_DECIDE", "transparent_culled");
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
    const long long differing = differing_bytes(reference, test);
    const long long texels = static_cast<long long>(reference.width) * reference.height;
    std::printf("  %s: %lld texels, %lld differing bytes\n", what.c_str(), texels, differing);
    return differing;
}

// The dumps are tens of megabytes each; four configurations would otherwise leave a few hundred
// megabytes of PNGs in the temporary directory.
void remove_dumps(const std::filesystem::path& work, const char* name)
{
    std::error_code ignored;
    for (const char* suffix : {"-on_depth.png", "-off_depth.png", "-on_shadow.png", "-off_shadow.png", "-on_color.png",
                               "-off_color.png", "-on.log", "-off.log"})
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

    // The transparent list's culling, which is a different question: those instances write no
    // depth and cast no shadow, so the depth and shadow dumps are the *easy* half -- what the
    // change could actually break is the picture. The colour comparison therefore has to carry
    // the check, and it has to carry a tolerance, because the shaded frame is not reproducible
    // texel for texel (see the README: draw order decides which of two instances at exactly the
    // same depth wins, and the cull pass allocates slots with atomics). What is asserted is
    // what the numbers support: both switches do what they say, the depth and shadow buffers
    // are untouched, and the colour moves no more than the same order as the opaque list's
    // culling already does -- thousands of texels would mean visible instances were dropped.
    {
        std::printf("transparent-culling:\n");
        Config config{"transparent", "50000", true, nullptr, nullptr};
        const Render on = render(binary, config, true, work);
        if (on.skip)
        {
            return kSkipReturnCode;
        }
        // The same scene with the transparent list left alone, and a third run of that same
        // setting, which is the noise floor the first comparison is read against.
        config.no_transparent = true;
        const Render off = render(binary, config, true, work);
        const Render control = render(binary, config, true, work);
        if (off.skip || control.skip)
        {
            return kSkipReturnCode;
        }
        if (on.ok && off.ok && control.ok)
        {
            check(compare("depth", on.depth, off.depth) == 0,
                  "the transparent decisions changed no depth texel (they write none)");
            check(compare("shadow", on.shadow, off.shadow) == 0,
                  "the transparent decisions changed no shadow texel (they cast none)");
            const long long changed = compare("colour", on.color, off.color);
            const long long floor = compare("colour-control", off.color, control.color);
            check(changed >= 0 && floor >= 0, "the colour dumps were readable");
            std::printf("  colour changed %lld bytes of %zu (a texel is four of them) against a %lld byte floor\n",
                        changed, on.color.texels() * 4u, floor);
            // A wrong rejection drops a visible instance, which changes tens of thousands of
            // texels -- hundreds of thousands of bytes. The bound sits an order of magnitude
            // below that and two above what the LSB-level differences have measured.
            check(changed <= 20000, "the transparent decisions left the picture alone to within the noise");
        }
        remove_dumps(work, config.name);
    }

    // The one place where the comparison is not a bound but an equality. The scene size matters:
    // the stress scene puts its instances on a ring around the centre, and once it is big enough
    // two of their surfaces land on the same depth in the same pixel -- which is what makes the
    // frame irreproducible run to run (121 of 921600 texels between two runs of one configuration
    // at 50000 instances with the culling switched off entirely) and what leaves a systematic
    // ~2000-byte colour difference behind even when the order is fixed. At a thousand instances
    // none of that happens: with the deterministic order the frame is a function of the scene, and
    // the culling removes hundreds of instances without moving one byte of the colour, the depth
    // or the shadow map. The counts are asserted next to it so the check cannot pass vacuously.
    {
        std::printf("sparse-exact (the culling removes instances and moves no byte):\n");
        Config config{"sparse", "1000", true, nullptr, nullptr};
        config.counters = true;
        config.pinned = true;
        config.deterministic_order = true;
        const Render on = render(binary, config, true, work); // both culling paths
        if (on.skip)
        {
            return kSkipReturnCode;
        }
        // The same scene with the decisions switched off entirely, twice: the second run is the
        // noise floor this configuration has, and it is zero here rather than the ~120 texels
        // the dense scenes have.
        const Render off = render(binary, config, false, work);
        const Render control = render(binary, config, false, work);
        if (off.skip || control.skip)
        {
            return kSkipReturnCode;
        }
        if (on.ok && off.ok && control.ok)
        {
            std::printf("  culled: opaque %lld, transparent %lld (and %lld / %lld with them off)\n", on.opaque_culled,
                        on.transparent_culled, off.opaque_culled, off.transparent_culled);
            check(on.opaque_culled > 0 && on.transparent_culled > 0,
                  "both culling paths removed instances in this configuration");
            check(off.opaque_culled == 0 && off.transparent_culled == 0,
                  "and neither removed anything with VKENGINE_NO_HIZ");
            const long long changed = compare("colour", on.color, off.color);
            std::printf("  %lld colour bytes changed by the culling\n", changed);
            check(changed == 0, "the culling changed no colour byte at all");
            check(compare("depth", on.depth, off.depth) == 0, "the culling changed no depth byte");
            check(compare("shadow", on.shadow, off.shadow) == 0, "the culling changed no shadow byte");
            check(compare("colour-control", off.color, control.color) == 0,
                  "and two runs of one configuration produced the same frame");
        }
        remove_dumps(work, config.name);
    }

    std::printf("ground_truth: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
