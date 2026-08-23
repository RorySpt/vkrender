# Cross-compiler warning configuration for vkengine sources.
# Only applied to our own target; third-party code keeps its defaults.

function(vkengine_enable_warnings target)
  if(MSVC)
    # clang-cl reports MSVC=ON. /Zc:__cplusplus makes __cplusplus report the real
    # standard (clang-cl otherwise keeps MSVC's 199711L value).
    # -Wno-missing-field-initializers: Vulkan structs are intentionally partially
    # initialized (remaining fields are value-initialized to zero).
    # -Wno-unused-private-field: VMA's internal placeholder triggers this.
    target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus
      -Wno-missing-field-initializers -Wno-unused-private-field)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
  endif()
endfunction()
