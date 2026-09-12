#pragma once

// Plumbing for the tests that *run* the engine instead of linking it.
//
// These are integration tests: what they assert -- the per-frame cull counters, the depth and
// shadow dumps -- only exists after a frame has actually been rendered, so they need a Vulkan
// device and a display server. CMake registers them only under VKENGINE_ENABLE_GPU_TESTS (off
// by default), and they report SKIP_RETURN_CODE when the engine cannot start at all rather
// than failing on a machine that has no device.
//
// The engine binary arrives as argv[1] (CMake passes "$<TARGET_FILE:vkengine>"), so the test
// never has to guess a build directory. The environment is set on this process and inherited
// by the child, which is what the engine's diagnostic switches are read from.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <sys/wait.h>
#endif

namespace vkengine::test
{

// The engine's own exit codes (src/main.cpp): 1 cannot create a surface, 2 bad arguments,
// 3 validation was required but is not active. Those three mean "this machine cannot run the
// engine", which is a skip; anything else without a verdict is a failure.
inline constexpr int kSkipReturnCode = 77; // must match SKIP_RETURN_CODE in CMakeLists.txt

inline void set_env(const std::string& name, const std::string& value)
{
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    setenv(name.c_str(), value.c_str(), 1);
#endif
}

inline void unset_env(const std::string& name)
{
#if defined(_WIN32)
    _putenv_s(name.c_str(), ""); // an empty value removes the variable
#else
    unsetenv(name.c_str());
#endif
}

// Every VKENGINE_* switch this test binary touches, cleared: a diagnostic left over in the
// parent's environment would otherwise change what the child renders and quietly invalidate
// the comparison.
inline void clear_engine_env()
{
    // Every switch any section of any of these tests sets. A switch that is missing here leaks
    // into the next section: VKENGINE_NO_HIZ_TRANSPARENT did exactly that, and the section that
    // was supposed to run with the transparent culling on ran with it off -- which looked like
    // a culling that removed nothing rather than like a test that asked for the wrong thing.
    for (const char* name : {"VKENGINE_CULL_STATS",        "VKENGINE_FREEZE_MOTION",
                             "VKENGINE_NO_JITTER",         "VKENGINE_FIXED_TIMESTEP",
                             "VKENGINE_DIAG_ORBIT",        "VKENGINE_NO_HIZ",
                             "VKENGINE_NO_HIZ_CASCADE",    "VKENGINE_NO_HIZ_TRANSPARENT",
                             "VKENGINE_HIZ_COUNT_ONLY",    "VKENGINE_HIZ_IGNORE_MOTION",
                             "VKENGINE_HIZ_MOTION_MARGIN", "VKENGINE_OCCLUSION_BIAS",
                             "VKENGINE_TAA_FEEDBACK",      "VKENGINE_SHARPEN_MOTION",
                             "VKENGINE_STRESS_LIGHTS",     "VKENGINE_LOD_THRESHOLD",
                             "VKENGINE_NO_SSAO",           "VKENGINE_NO_CHUNK_CULL",
                             "VKENGINE_NO_TRANSPARENT",    "VKENGINE_CAMERA_YAW",
                             "VKENGINE_CAMERA_PITCH",      "VKENGINE_LOG"})
    {
        unset_env(name);
    }
}

struct Run
{
    int exit_code = -1;
    bool verdict_passed = false; // "Validation smoke test passed: ..."
    bool verdict_failed = false; // "Validation smoke test failed: ..."
    std::string output; // stdout + stderr, as the engine wrote them
};

// Runs the engine with `args`, capturing everything it prints. The command goes through the
// shell because that is what `> file 2>&1` needs; both the binary and the arguments are
// quoted, so paths with spaces survive.
//
// Windows needs the `call` in front, and not for style: `cmd /c` strips the first and last
// quote of its command line when that line starts with a quote, which is exactly the shape of
// `"C:\path with spaces\vkengine.exe" --smoke-test > "log"` -- the leading quote is removed
// and the path is read as a command called `C:\path`. A body that starts with `call` is not
// subject to that rule, and the exit code still comes back as the program's.
inline Run run_engine(const std::string& binary, const std::vector<std::string>& args,
                      const std::filesystem::path& log_path)
{
    std::ostringstream command;
#if defined(_WIN32)
    command << "call ";
#endif
    command << '"' << binary << '"';
    for (const std::string& arg : args)
    {
        command << " \"" << arg << '"';
    }
    command << " > \"" << log_path.string() << "\" 2>&1";

    const int status = std::system(command.str().c_str());

    Run run;
#if defined(_WIN32)
    run.exit_code = status;
#else
    run.exit_code = (status != -1 && WIFEXITED(status)) ? WEXITSTATUS(status) : -1;
#endif

    std::ifstream log(log_path);
    std::ostringstream text;
    text << log.rdbuf();
    run.output = text.str();
    run.verdict_passed = run.output.find("Validation smoke test passed") != std::string::npos;
    run.verdict_failed = run.output.find("Validation smoke test failed") != std::string::npos;
    return run;
}

// Whether a run that produced no verdict should be treated as a skip rather than a failure.
// Only the three codes main.cpp reserves for "this machine cannot run the engine at all"
// qualify; a crash (a huge or negative code) or a validation failure does not.
inline bool is_environment_skip(const Run& run)
{
    if (run.verdict_passed || run.verdict_failed)
    {
        return false;
    }
    return run.exit_code == 1 || run.exit_code == 2 || run.exit_code == 3;
}

// The value of `key` on the first line containing `tag`, or -1 when either is absent. The tag
// matters because several blocks print the same key names: `decided=` appears in
// STAT_HIZ_DECIDE (the camera's block) and again in every STAT_CULL_CASCADE line, so a search
// over the whole output would answer with whichever came first.
inline long long counter(const std::string& output, const std::string& tag, const std::string& key)
{
    std::istringstream lines(output);
    std::string line;
    while (std::getline(lines, line))
    {
        if (line.find(tag) == std::string::npos)
        {
            continue;
        }
        const size_t at = line.find(key + "=");
        if (at == std::string::npos)
        {
            continue;
        }
        return std::strtoll(line.c_str() + at + key.size() + 1, nullptr, 10);
    }
    return -1;
}

// The lines of `output` that mention `tag`, joined, for reporting a failure with the numbers
// that produced it.
inline std::string lines_with(const std::string& output, const std::string& tag)
{
    std::istringstream lines(output);
    std::string line;
    std::string result;
    while (std::getline(lines, line))
    {
        if (line.find(tag) != std::string::npos)
        {
            result += line + "\n";
        }
    }
    return result;
}

} // namespace vkengine::test
