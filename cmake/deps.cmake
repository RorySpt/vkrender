# Dependency consumption for vkengine.
#
# vkengine does not acquire its dependencies. It reads them from
#
#   binaries/third_party/<platform>/<configure>/<package>/{include,lib,bin,share,license}
#
# a tree produced out-of-band by setup.bat / setup.sh, which drive vcpkg. The build
# system never invokes vcpkg and has no FetchContent step: acquiring a dependency set and building
# the engine are separate acts with separate cadences, and running one inside the other makes every
# configure pay for a dependency solve, puts a package manager in the critical path of a build, and
# turns the compiler used for third-party code into a property of the engine's own configuration.
#
# Configure is part of the path, as a sibling of the package rather than a subdirectory inside it:
#
#   binaries/third_party/windows-x64/debug/glfw3/lib/glfw3.lib
#   binaries/third_party/windows-x64/release/glfw3/lib/glfw3.lib
#
# That is what lets one configure step of a multi-config generator reach both trees. Nothing here
# resolves a configuration at configure time -- every path is selected with $<CONFIG> at generate
# time -- so the same configure produces a working Debug and a working Release build.

set(VKENGINE_THIRD_PARTY "${CMAKE_SOURCE_DIR}/binaries/third_party/${VKENGINE_PLATFORM_TAG}")

# Which configurations the tree actually holds. Both are not required: a Debug-only checkout is a
# legitimate state, and the checks below only demand what is there.
set(VKENGINE_THIRD_PARTY_CONFIGS "")
foreach(_config debug release)
  if(IS_DIRECTORY "${VKENGINE_THIRD_PARTY}/${_config}")
    list(APPEND VKENGINE_THIRD_PARTY_CONFIGS "${_config}")
  endif()
endforeach()

if(NOT VKENGINE_THIRD_PARTY_CONFIGS)
  message(FATAL_ERROR
    "No third-party tree at '${VKENGINE_THIRD_PARTY}'.\n"
    "vkengine consumes its dependencies rather than acquiring them; build the set once with\n"
    "  setup.bat                                (Windows)\n"
    "  ./setup.sh                               (Linux, macOS)\n"
    "and it will appear under binaries/third_party/<platform>/<configure>/<package>/.")
endif()

# Fails the configure rather than the link, where the complaint would name a .lib file and leave
# the reader to work out which package it belonged to.
function(vkengine_require_package package)
  foreach(_config IN LISTS VKENGINE_THIRD_PARTY_CONFIGS)
    if(NOT IS_DIRECTORY "${VKENGINE_THIRD_PARTY}/${_config}/${package}")
      message(FATAL_ERROR
        "Third-party package '${package}' is missing for ${_config}.\n"
        "  expected: ${VKENGINE_THIRD_PARTY}/${_config}/${package}\n"
        "Re-run setup.bat or ./setup.sh, which build every configuration this tree can hold.")
    endif()
  endforeach()
endfunction()

# Declares one package as a target, resolving to whichever tree the configuration being built
# needs.
#
# Every archive in the package's lib/ is linked. A package may install more than one (shaderc
# splits into several), the directory belongs to that package alone, and enumerating the files is
# what keeps this table free of per-package knowledge that would silently rot when a library is
# upgraded.
function(vkengine_import_package target package)
  cmake_parse_arguments(ARG "" "" "EXTRA_INCLUDE_DIRS;DEPENDS" ${ARGN})
  vkengine_require_package(${package})

  # A name containing "::" may only be an alias or an imported target, so the target is declared
  # under a plain name and aliased to the conventional spelling the project uses.
  string(REPLACE "::" "_" _name "${target}")
  add_library(${_name} INTERFACE)
  if(NOT "${_name}" STREQUAL "${target}")
    add_library(${target} ALIAS ${_name})
  endif()

  set(_root "$<IF:$<CONFIG:Debug>,${VKENGINE_THIRD_PARTY}/debug,${VKENGINE_THIRD_PARTY}/release>")
  # SYSTEM: third-party headers are not held to this project's warning level. VMA is the noisiest
  # of them under clang-cl, and its warnings are not actionable from here.
  target_include_directories(${_name} SYSTEM INTERFACE "${_root}/${package}/include")
  # A package that installs its headers in a subdirectory of include/ says so here. VMA is the one
  # that does: it lands in include/vma/, while the project includes <vk_mem_alloc.h>, the spelling
  # the library documents for itself.
  foreach(_extra IN LISTS ARG_EXTRA_INCLUDE_DIRS)
    target_include_directories(${_name} SYSTEM INTERFACE "${_root}/${package}/${_extra}")
  endforeach()

  foreach(_config IN LISTS VKENGINE_THIRD_PARTY_CONFIGS)
    file(GLOB _archives "${VKENGINE_THIRD_PARTY}/${_config}/${package}/lib/*")
    if(_config STREQUAL "debug")
      set(_selected "$<CONFIG:Debug>")
    else()
      set(_selected "$<NOT:$<CONFIG:Debug>>")
    endif()
    foreach(_archive IN LISTS _archives)
      target_link_libraries(${_name} INTERFACE "$<${_selected}:${_archive}>")
    endforeach()
  endforeach()

  # Package-to-package dependencies, declared by hand. They would have come from the package's own
  # CMake config had these targets been produced by find_package, which a multi-config build cannot
  # use here: the config to read depends on a configuration that is not chosen until generate time.
  foreach(_dep IN LISTS ARG_DEPENDS)
    target_link_libraries(${_name} INTERFACE ${_dep})
  endforeach()
endfunction()

# A header-only package has no lib/ and needs no more than the include directory above; the call is
# still made so that a missing package is reported the same way.

vkengine_import_package(Vulkan::Headers vulkan-headers)
vkengine_import_package(VulkanLoader vulkan-loader)
vkengine_import_package(glfw glfw3)
vkengine_import_package(glm::glm glm)
# spdlog is built against an external fmt, which is its vcpkg default, and its headers include
# <fmt/...> directly. fmt is therefore named in the manifest as a dependency of the set rather than
# left to arrive transitively, since this file includes it on its own account.
vkengine_import_package(fmt fmt)
vkengine_import_package(spdlog::spdlog spdlog DEPENDS fmt)
vkengine_import_package(VulkanMemoryAllocator vulkan-memory-allocator EXTRA_INCLUDE_DIRS include/vma)
# shaderc is the front end only: its archive holds the shaderc layer, and the symbols it calls
# into glslang and SPIRV-Tools are resolved at link time from their own packages. That relationship
# is recorded in shaderc's CMake config, which this build cannot read (see the note above), so it is
# written out here -- and those packages are named in the manifest too, rather than relied on as
# transitive arrivals, because this file links them directly.
vkengine_import_package(glslang glslang)
vkengine_import_package(spirv-tools spirv-tools)
vkengine_import_package(spirv-headers spirv-headers)
vkengine_import_package(ShaderCompiler shaderc DEPENDS glslang spirv-tools spirv-headers)
vkengine_import_package(imgui imgui)
vkengine_import_package(stb stb)
vkengine_import_package(cgltf cgltf)
vkengine_import_package(nlohmann_json nlohmann-json)

# VMA is used with the Vulkan functions loaded through the loader rather than through the
# volk-style dispatch it can generate, so it must resolve them from the linked loader.
target_compile_definitions(VulkanMemoryAllocator INTERFACE VMA_STATIC_VULKAN_FUNCTIONS=1)

# shaderc's headers expose a C++ API that is only complete when the static library's own
# definitions are set; without this the declarations and the archive disagree.
target_compile_definitions(ShaderCompiler INTERFACE SHADERC_STATIC)

# The ImGui backends include <GLFW/glfw3.h> and expect it to pull in Vulkan, as it does only when
# this is defined.
target_compile_definitions(imgui INTERFACE GLFW_INCLUDE_VULKAN)

# Treats any remaining third-party headers as system headers. Call after every dependency has been
# declared.
macro(vkengine_mark_system target)
  if(NOT TARGET ${target})
    return()
  endif()
  get_target_property(_real ${target} ALIASED_TARGET)
  if(_real)
    set(_tgt ${_real})
  else()
    set(_tgt ${target})
  endif()
  get_target_property(_inc_dirs ${_tgt} INTERFACE_INCLUDE_DIRECTORIES)
  if(_inc_dirs)
    target_include_directories(${_tgt} SYSTEM INTERFACE ${_inc_dirs})
  endif()
endmacro()
