// Every dump switch must produce a run that the validation layer is happy with.
//
// The dumps are the project's ground truth, and a dump that was never checked against the
// validation layer is a copy that happens to work on one driver. That is not hypothetical:
// `--dump-hiz` copied a Hi-Z pyramid image created without VK_IMAGE_USAGE_TRANSFER_SRC_BIT
// from stage 8 until this test existed -- the images compared fine, because the driver
// performed the copy anyway, and every one of those runs was carrying 20 validation errors
// that nothing read. `--dump-velocity` had the same defect in the same place (its target
// lacked the usage flag) and it was found the same way.
//
// The check is deliberately dull: run the engine once per dump switch, and require the smoke
// verdict to pass -- which it only does when the validation layer reported no errors.
//
// Usage: test_dump_flags <path-to-vkengine>

#include "engine_run.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

using vkengine::test::kSkipReturnCode;
using vkengine::test::Run;

int failures = 0;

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
    const std::filesystem::path work = std::filesystem::temp_directory_path() / "vkengine_dump_flags";
    std::error_code ignored;
    std::filesystem::create_directories(work, ignored);

    // One entry per dump switch, each written to its own file so a missing or misnamed one is
    // visible in the failure output.
    const std::vector<std::pair<std::string, std::string>> dumps = {
        {"--dump-depth", "depth.png"},       {"--dump-shadow-map", "shadow.png"}, {"--dump-hiz", "hiz.png"},
        {"--dump-velocity", "velocity.png"}, {"--dump-color", "color.png"},       {"--screenshot", "screenshot.png"},
    };

    for (const auto& [flag, file] : dumps)
    {
        vkengine::test::clear_engine_env();
        // A frozen scene with a fixed timestep: the run's contents do not matter here, only
        // that the copy it performs is a legal one.
        vkengine::test::set_env("VKENGINE_FIXED_TIMESTEP", "0.0166667");
        vkengine::test::set_env("VKENGINE_FREEZE_MOTION", "1");
        vkengine::test::set_env("VKENGINE_NO_JITTER", "1");

        const std::filesystem::path output = work / file;
        const std::vector<std::string> args = {"--smoke-test", "--frames",     "8", "--stress", "5000",
                                               flag,           output.string()};
        const Run run = vkengine::test::run_engine(binary, args, work / (file + ".log"));
        if (vkengine::test::is_environment_skip(run))
        {
            std::printf("SKIP: the engine did not start (exit %d)\n", run.exit_code);
            return kSkipReturnCode;
        }
        if (!run.verdict_passed)
        {
            std::printf("FAIL: %s: the run reported %s (exit %d):\n%s\n", flag.c_str(),
                        run.verdict_failed ? "validation errors" : "no verdict", run.exit_code,
                        vkengine::test::lines_with(run.output, "[vulkan]").c_str());
            ++failures;
            continue;
        }
        if (!std::filesystem::exists(output) || std::filesystem::file_size(output) == 0)
        {
            std::printf("FAIL: %s: no file was written to '%s'\n", flag.c_str(), output.string().c_str());
            ++failures;
            continue;
        }
        std::printf("  %s: clean run, %lld bytes written\n", flag.c_str(),
                    static_cast<long long>(std::filesystem::file_size(output)));
        std::filesystem::remove(output, ignored);
        std::filesystem::remove(work / (file + ".log"), ignored);
    }

    std::printf("dump_flags: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
