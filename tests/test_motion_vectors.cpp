// The motion vectors' ground truth, and the regression for the one path the depth and shadow
// dumps cannot see.
//
// The occlusion certificate and the motion vectors read the *same* value -- the instance's
// previous transform -- and the stage 8 defect in how that value was seeded was measured
// through the certificate only (one frame slot in three culled a third of what the others
// did). The velocity buffer was the other reader, and no dump could show it: the depth and
// shadow maps were byte-identical across the whole defect. This file closes that gap with a
// dump of the velocity target itself (`--dump-velocity`, two 16-bit halves per texel).
//
// What a still frame must look like is a measurement, not an assumption. With the scene
// frozen and the camera still, every texel is +/-0 except the sky, whose motion vectors are
// produced by *reprojection* rather than by two matrices cancelling: those land at 1e-7 in UV
// units, which is rounding noise and shows up as subnormal halves. The assertions are
// therefore about magnitude, and the defect they have to catch is orders of magnitude larger.
//
// Usage: test_motion_vectors <path-to-vkengine>

#include "engine_run.hpp"

// The PNG decoder is compiled into each test binary rather than into a library: two test
// targets use it, and a library for two consumers would need its own warning setup. The
// defines have to precede the first include of the header, which png_dump.hpp makes.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "png_dump.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

using vkengine::test::Image;
using vkengine::test::kSkipReturnCode;
using vkengine::test::load_image;
using vkengine::test::max_abs_half;
using vkengine::test::motion_difference;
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

// The sky's reprojection noise, which is the largest thing a *still* frame contains: measured
// at 4.4e-06 in UV units, from the sky shader recomputing its reprojection instead of letting
// two identical matrices cancel. The tolerance is twenty times that, and still two orders of
// magnitude below the smallest real velocity the stress scene produces (an instance moving a
// few centimetres per frame is ~0.01).
constexpr float kStillTolerance = 1e-4f;
constexpr float kMotionDetected = 1e-3f;

struct Result
{
    Image velocity;
    bool ok = false;
    bool skip = false;
};

Result render(const std::string& binary, const std::filesystem::path& work, const std::string& name, int frames,
              bool frozen, const char* orbit, const char* stress)
{
    vkengine::test::clear_engine_env();
    vkengine::test::set_env("VKENGINE_FIXED_TIMESTEP", "0.0166667");
    if (frozen)
    {
        vkengine::test::set_env("VKENGINE_FREEZE_MOTION", "1");
        vkengine::test::set_env("VKENGINE_NO_JITTER", "1");
    }
    if (orbit != nullptr)
    {
        vkengine::test::set_env("VKENGINE_DIAG_ORBIT", orbit);
    }

    const std::filesystem::path png = work / (name + ".png");
    const std::vector<std::string> args = {"--smoke-test",    "--frames",  std::to_string(frames), "--stress", stress,
                                           "--dump-velocity", png.string()};

    Result result;
    const Run run = vkengine::test::run_engine(binary, args, work / (name + ".log"));
    if (!run.verdict_passed)
    {
        if (vkengine::test::is_environment_skip(run))
        {
            std::printf("SKIP: the engine did not start (exit %d)\n", run.exit_code);
            result.skip = true;
            return result;
        }
        std::printf("FAIL: %s rendered no passing verdict (exit %d):\n%s\n", name.c_str(), run.exit_code,
                    run.output.c_str());
        ++failures;
        return result;
    }

    result.velocity = load_image(png);
    result.ok = result.velocity.ok();
    if (!result.ok)
    {
        std::printf("FAIL: %s: cannot read the dump (%s)\n", name.c_str(), result.velocity.error.c_str());
        ++failures;
    }
    return result;
}

void report(const std::string& what, const Image& image)
{
    long long moving = 0;
    const float max_abs = max_abs_half(image, kMotionDetected, moving);
    std::printf("  %s: max|v|=%.6g, halves above %.0e: %lld\n", what.c_str(), max_abs, kMotionDetected, moving);
}

void remove_dump(const std::filesystem::path& work, const std::string& name)
{
    std::error_code ignored;
    std::filesystem::remove(work / (name + ".png"), ignored);
    std::filesystem::remove(work / (name + ".log"), ignored);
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
    const std::filesystem::path work = std::filesystem::temp_directory_path() / "vkengine_motion_vectors";
    std::error_code ignored;
    std::filesystem::create_directories(work, ignored);

    // A still frame, three runs ending on three different frame slots. The slots must agree:
    // that is the invariant the seeding defect broke, asserted here through the *other*
    // consumer of the same value.
    std::printf("frozen (three frame slots):\n");
    Result still[3];
    const int frames[3] = {19, 20, 21};
    for (int i = 0; i < 3; ++i)
    {
        still[i] =
            render(binary, work, "still_slot" + std::to_string((frames[i] - 1) % 3), frames[i], true, nullptr, "20000");
        if (still[i].skip)
        {
            return kSkipReturnCode;
        }
        if (still[i].ok)
        {
            report("slot " + std::to_string((frames[i] - 1) % 3), still[i].velocity);
        }
    }
    for (int i = 0; i < 3 && still[i].ok; ++i)
    {
        long long above = 0;
        const float max_abs = max_abs_half(still[i].velocity, kStillTolerance, above);
        check(max_abs <= kStillTolerance,
              "slot " + std::to_string((frames[i] - 1) % 3) + ": a still frame reports no motion");
        check(above == 0, "slot " + std::to_string((frames[i] - 1) % 3) + ": no half exceeds the still tolerance");
    }
    if (still[0].ok && still[1].ok && still[2].ok)
    {
        for (int i = 1; i < 3; ++i)
        {
            const auto difference = motion_difference(still[0].velocity, still[i].velocity, kStillTolerance);
            std::printf("  slot %d against slot %d: max|delta|=%.6g, halves beyond tolerance: %lld of %lld\n",
                        (frames[0] - 1) % 3, (frames[i] - 1) % 3, difference.max_abs, difference.beyond_tolerance,
                        difference.halves);
            check(difference.beyond_tolerance == 0, "the three frame slots produce the same motion vectors");
        }
        for (int i = 0; i < 3; ++i)
        {
            remove_dump(work, "still_slot" + std::to_string((frames[i] - 1) % 3));
        }
    }

    // A moving scene, which is here as the sensitivity control: if a dump that is always empty
    // could pass the assertions above, they would say nothing. The three slots are *not*
    // compared against each other in this configuration, and that is not an omission: with
    // VKENGINE_FIXED_TIMESTEP the frame counter is the clock, so runs of 19, 20 and 21 frames
    // end at three different instants of a moving scene and their dumps are supposed to
    // differ. Slot agreement under motion is what the frozen configuration above measures,
    // where the scene state is the same whatever the frame count.
    std::printf("moving (camera orbiting, instances moving):\n");
    for (int i = 0; i < 3; ++i)
    {
        const Result moving = render(binary, work, "moving_slot" + std::to_string((frames[i] - 1) % 3), frames[i],
                                     false, "0.02", "50000");
        if (moving.skip)
        {
            return kSkipReturnCode;
        }
        if (!moving.ok)
        {
            continue;
        }
        long long above = 0;
        const float max_abs = max_abs_half(moving.velocity, kMotionDetected, above);
        std::printf("  slot %d: max|v|=%.6g, halves above %.0e: %lld\n", (frames[i] - 1) % 3, max_abs, kMotionDetected,
                    above);
        check(max_abs > kMotionDetected,
              "slot " + std::to_string((frames[i] - 1) % 3) +
                  ": a moving frame reports motion, so the dump is not simply empty");
        remove_dump(work, "moving_slot" + std::to_string((frames[i] - 1) % 3));
    }

    std::printf("motion_vectors: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
