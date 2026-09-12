// The two counter invariants the occlusion design rests on, checked by running the engine and
// reading what it reports.
//
// 1. `slots` -- a decision must not depend on which frame slot made it. The decision buffer,
//    the pyramid and the object buffer are all per slot, and one of them silently was not the
//    same as the others: `Renderer::fill_objects` seeded its previous-transform table with the
//    identity matrix, which a slot that uploads its object buffer's static prefix exactly once
//    then kept for the whole run. Every slot but one therefore certified a sphere inflated by
//    the distance from the world origin, and a third of the frames culled 2964 instances where
//    the others culled 11540 (see docs/scene_architecture.md stage 8).
//
//    Nothing else in the project could see that: the rendered image was byte-identical, the
//    validation layer had nothing to report, and the unit tests never render a frame. Only the
//    per-frame counters did, so the counters are what get asserted here. The scene is frozen
//    and the timestep fixed so the three runs differ in exactly one thing -- which slot ends
//    the run -- and the assertion is that they agree.
//
// 2. `guard` -- the branch that withholds a decision must actually run. The certified sphere is
//    the instance's radius plus twice its observed step, which at these motion rates always
//    covers the one frame between deciding and applying, so `withheld_moved` was 0 in every
//    configuration measured and the "it left the certified region" path had never executed.
//    VKENGINE_HIZ_MOTION_MARGIN=0 certifies the current sphere only, and then any instance that
//    moves at all is withheld; the frozen run is the control that shows it is the motion doing
//    it.
//
// Usage: test_cull_counters <path-to-vkengine> slots|guard

#include "engine_run.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

using vkengine::test::counter;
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

// Every run starts from the same frozen, frame-deterministic scene: motion off, camera jitter
// off, motion driven by the frame counter rather than the wall clock, and the counter block
// switched on (it is off by default because reading it waits for the GPU).
void configure_frozen_scene()
{
    vkengine::test::set_env("VKENGINE_FREEZE_MOTION", "1");
    vkengine::test::set_env("VKENGINE_NO_JITTER", "1");
    vkengine::test::set_env("VKENGINE_FIXED_TIMESTEP", "0.0166667");
    vkengine::test::set_env("VKENGINE_CULL_STATS", "1");
}

struct Counters
{
    long long decided = -1; // what this frame's decision pass proved
    long long applied = -1; // what this frame's cull pass dropped
    long long withheld = -1; // decisions the cull pass refused to apply
};

Counters read_counters(const std::string& output)
{
    Counters c;
    c.decided = counter(output, "STAT_HIZ_DECIDE", "decided");
    c.withheld = counter(output, "STAT_HIZ_DECIDE", "withheld_moved");
    c.applied = counter(output, "STAT_CULL slots", "hiz_rejected");
    return c;
}

// The run's counters, or a skip when the engine could not start. Returns false when the caller
// should stop; `skip` says whether to report SKIP_RETURN_CODE.
bool fetch(const std::string& binary, const std::vector<std::string>& args, const std::filesystem::path& log,
           Counters& counters, bool& skip)
{
    const Run run = vkengine::test::run_engine(binary, args, log);
    if (!run.verdict_passed)
    {
        if (vkengine::test::is_environment_skip(run))
        {
            std::printf("SKIP: the engine did not start (exit %d). Last output:\n%s\n", run.exit_code,
                        run.output.substr(run.output.size() > 1200 ? run.output.size() - 1200 : 0).c_str());
            skip = true;
            return false;
        }
        std::printf("FAIL: the engine reported no passing verdict (exit %d):\n%s\n", run.exit_code, run.output.c_str());
        ++failures;
        return false;
    }
    counters = read_counters(run.output);
    if (counters.decided < 0 || counters.applied < 0 || counters.withheld < 0)
    {
        std::printf("FAIL: the run passed but its counters are missing:\n%s\n",
                    vkengine::test::lines_with(run.output, "STAT_").c_str());
        ++failures;
        return false;
    }
    return true;
}

int check_slots(const std::string& binary, const std::filesystem::path& work)
{
    configure_frozen_scene();

    // Three frame counts whose last rendered frame falls in a different slot, so the three runs
    // end with three different slots populated: frame i uses slot i % 3.
    const int frames[3] = {12, 13, 14};
    Counters per_slot[3];
    for (int i = 0; i < 3; ++i)
    {
        const std::vector<std::string> args = {"--smoke-test", "--stress", "20000", "--frames",
                                               std::to_string(frames[i])};
        bool skip = false;
        if (!fetch(binary, args, work / "vkengine_slot_run.log", per_slot[i], skip))
        {
            return skip ? kSkipReturnCode : 1;
        }
        std::printf("frames=%d (slot %d): decided=%lld applied=%lld withheld=%lld\n", frames[i], (frames[i] - 1) % 3,
                    per_slot[i].decided, per_slot[i].applied, per_slot[i].withheld);
    }

    // The invariant this file exists for.
    check(per_slot[0].decided == per_slot[1].decided && per_slot[1].decided == per_slot[2].decided,
          "the three frame slots decide the same number of instances");
    check(per_slot[0].decided > 0, "the decision pass proved at least one instance occluded");
    // With a frozen scene and a fixed timestep the counters are in a steady state, so what this
    // frame applied is what the previous frame with this slot decided -- and the two must agree.
    for (int i = 0; i < 3; ++i)
    {
        check(per_slot[i].applied == per_slot[i].decided,
              "frame " + std::to_string(frames[i]) + ": applied == decided");
        check(per_slot[i].withheld == 0, "frame " + std::to_string(frames[i]) + ": nothing was withheld while frozen");
    }
    return failures == 0 ? 0 : 1;
}

int check_guard(const std::string& binary, const std::filesystem::path& work)
{
    vkengine::test::set_env("VKENGINE_FIXED_TIMESTEP", "0.0166667");
    vkengine::test::set_env("VKENGINE_CULL_STATS", "1");
    vkengine::test::set_env("VKENGINE_HIZ_MOTION_MARGIN", "0"); // certify the current sphere only

    const std::vector<std::string> args = {"--smoke-test", "--stress", "50000", "--frames", "20"};

    Counters moving;
    bool skip = false;
    if (!fetch(binary, args, work / "vkengine_guard_run.log", moving, skip))
    {
        return skip ? kSkipReturnCode : 1;
    }
    std::printf("margin=0, moving: decided=%lld applied=%lld withheld=%lld\n", moving.decided, moving.applied,
                moving.withheld);
    check(moving.withheld > 0, "an instance that left the certified region is withheld, not dropped");
    check(moving.applied + moving.withheld > 0, "the guard ran at all");

    // The control: the same certificate, the same scene, nothing moving. Containment now holds
    // exactly, so the branch that never ran in the default configuration must stay silent here
    // too -- otherwise the number above would not be evidence about motion.
    vkengine::test::set_env("VKENGINE_FREEZE_MOTION", "1");
    vkengine::test::set_env("VKENGINE_NO_JITTER", "1");
    Counters frozen;
    if (!fetch(binary, args, work / "vkengine_guard_frozen_run.log", frozen, skip))
    {
        return skip ? kSkipReturnCode : 1;
    }
    std::printf("margin=0, frozen: decided=%lld applied=%lld withheld=%lld\n", frozen.decided, frozen.applied,
                frozen.withheld);
    check(frozen.withheld == 0, "with nothing moving, the certificate is exact and nothing is withheld");
    check(frozen.decided > 0, "the frozen control still decides something");
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::printf("usage: %s <path-to-vkengine> slots|guard\n", argv[0]);
        return 2;
    }
    const std::string binary = argv[1];
    const std::string mode = argv[2];
    if (!std::filesystem::exists(binary))
    {
        std::printf("SKIP: no engine binary at '%s'\n", binary.c_str());
        return kSkipReturnCode;
    }

    vkengine::test::clear_engine_env();
    const std::filesystem::path work = std::filesystem::temp_directory_path();

    int code = 2;
    if (mode == "slots")
    {
        code = check_slots(binary, work);
    }
    else if (mode == "guard")
    {
        code = check_guard(binary, work);
    }
    else
    {
        std::printf("unknown mode '%s' (expected slots or guard)\n", mode.c_str());
        return 2;
    }
    std::printf("%s: %s\n", mode.c_str(), code == 0 ? "PASS" : (code == kSkipReturnCode ? "SKIP" : "FAIL"));
    return code;
}
