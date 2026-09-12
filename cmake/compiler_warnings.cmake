# Cross-compiler warning configuration for vkengine sources.
# Only applied to our own target; third-party code keeps its defaults.

function(vkengine_enable_warnings target)
  # NOMINMAX on Windows, for every target of ours.
  #
  # <windows.h> defines min and max as function-like macros, and anything that includes it --
  # spdlog's Windows sinks do -- poisons every later use of std::min, std::max and
  # std::numeric_limits<T>::max() in the same translation unit. glm's packing header is the one
  # that fails first here, several includes deep, with an error that names the standard library
  # rather than the macro that caused it.
  #
  # Defining it on the command line rather than in a header is what makes it hold: the macro has
  # to be absent before <windows.h> is first read, and no header of ours can promise to be
  # included that early.
  if(WIN32)
    target_compile_definitions(${target} PRIVATE NOMINMAX)
  endif()
  if(MSVC)
    # clang-cl reports MSVC=ON. /Zc:__cplusplus makes __cplusplus report the real
    # standard (clang-cl otherwise keeps MSVC's 199711L value).
    # -Wno-missing-field-initializers: Vulkan structs are intentionally partially
    # initialized (remaining fields are value-initialized to zero).
    # -Wno-unused-private-field: VMA's internal placeholder triggers this.
    #
    # /EHsc is spelled out rather than inherited: clang-cl disables exceptions by default, the
    # project needs them (the scene file loader catches JSON parse errors), and CMake's own
    # default lives in CMAKE_CXX_FLAGS -- a cache variable that a reconfigure can drop (a
    # compiler change resets it). Losing it does not fail the build immediately either: only
    # sources compiled afterwards break, so an incremental build can keep working with the
    # stale objects of the previous flag set while a clean build of the same tree fails.
    target_compile_options(${target} PRIVATE /EHsc /W4 /permissive- /Zc:__cplusplus
      -Wno-missing-field-initializers -Wno-unused-private-field)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
  endif()
endfunction()
