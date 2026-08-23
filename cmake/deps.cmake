# Dependency acquisition for vkengine.
#
# Network note: on this machine plain `git clone` to github.com fails (TLS is
# dropped by the local proxy), but HTTP(S) downloads work. All dependencies are
# therefore fetched from pre-downloaded tarballs in third_party/downloads via
# file:// URLs (see the download script / the curl commands used to populate it).
# On Linux (CI) the shaderc branch falls back to a normal FetchContent git fetch.

include(FetchContent)

set(VKENGINE_DEPS_CACHE "${CMAKE_SOURCE_DIR}/third_party/downloads"
    CACHE PATH "Local tarball cache used by FetchContent")

# Declares a FetchContent dependency from the local tarball cache when present
# (this machine), otherwise falls back to the canonical GitHub archive URL
# (normal machines / CI). This keeps the dependency set reproducible in both cases.
macro(vkengine_declare_tarball fetch_name file_name repo tag sha256)
  set(_url "file://${VKENGINE_DEPS_CACHE}/${file_name}.tar.gz")
  if(NOT EXISTS "${VKENGINE_DEPS_CACHE}/${file_name}.tar.gz")
    set(_url "https://github.com/${repo}/archive/refs/tags/${tag}.tar.gz")
  endif()
  FetchContent_Declare(${fetch_name} URL "${_url}" URL_HASH "SHA256=${sha256}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
endmacro()

vkengine_declare_tarball(vulkan-headers vulkan-headers KhronosGroup/Vulkan-Headers vulkan-sdk-1.4.328.1
  774a559ffe0032b452bd7ecd5f7bd8da74ff0f344d8591d12538f7da7662f601)
vkengine_declare_tarball(glfw glfw glfw/glfw 3.4
  18342418645b8707745b3dae3074691aece6e38d1078b579fb202bc4ec8ba4e8)
vkengine_declare_tarball(VulkanMemoryAllocator VMA GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator v3.2.1
  27cfe4617d92f14cdb3c1b93165844af24c7bea29a95dbae44ce0e43846bf27c)
vkengine_declare_tarball(glm glm g-truc/glm 1.0.1
  c790ec09be74ee7336f4abea958e7cddad4308338fcd97c8de322f9d581cdd78)
vkengine_declare_tarball(spdlog spdlog gabime/spdlog v1.17.0
  2d6e0db3730a2cd847bf3f08f4b8c16d8bf8c95ab65fb34576b96d767dce5fdc)

FetchContent_MakeAvailable(vulkan-headers)

# --- GLFW ---
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glfw)

# --- Vulkan Memory Allocator (header-only, INTERFACE target VulkanMemoryAllocator) ---
FetchContent_MakeAvailable(VulkanMemoryAllocator)
target_compile_definitions(VulkanMemoryAllocator INTERFACE VMA_STATIC_VULKAN_FUNCTIONS=1)

# --- glm ---
FetchContent_MakeAvailable(glm)

# --- spdlog ---
set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(spdlog)
if(MSVC)
  # clang-cl leaves exceptions off by default; spdlog's library needs them.
  target_compile_options(spdlog PRIVATE /EHsc)
endif()

# --- Vulkan loader + shader compiler ---
if(WIN32)
  # Link the loader and shaderc from the LunarG Vulkan SDK. The SDK ships MSVC-ABI
  # static libs (vulkan-1.lib, shaderc_combined.lib) that are link-compatible with
  # clang-cl, avoiding a from-source build of shaderc and its transitive fetches.
  set(VK_SDK_ROOT "$ENV{VULKAN_SDK}")
  if(NOT VK_SDK_ROOT)
    message(FATAL_ERROR "VULKAN_SDK is not set. Install the LunarG Vulkan SDK or set the VULKAN_SDK environment variable.")
  endif()
  foreach(_required_file Include/vulkan/vulkan.h Lib/vulkan-1.lib Lib/shaderc_combined.lib)
    if(NOT EXISTS "${VK_SDK_ROOT}/${_required_file}")
      message(FATAL_ERROR "Vulkan SDK is incomplete: ${VK_SDK_ROOT}/${_required_file} was not found")
    endif()
  endforeach()

  add_library(VulkanLoader UNKNOWN IMPORTED)
  set_target_properties(VulkanLoader PROPERTIES
    IMPORTED_LOCATION "${VK_SDK_ROOT}/Lib/vulkan-1.lib")

  add_library(ShaderCompiler UNKNOWN IMPORTED)
  set_target_properties(ShaderCompiler PROPERTIES
    IMPORTED_LOCATION_DEBUG   "${VK_SDK_ROOT}/Lib/shaderc_combinedd.lib"
    IMPORTED_LOCATION_RELEASE "${VK_SDK_ROOT}/Lib/shaderc_combined.lib"
    IMPORTED_LOCATION         "${VK_SDK_ROOT}/Lib/shaderc_combined.lib")
  target_include_directories(ShaderCompiler INTERFACE "${VK_SDK_ROOT}/Include")
  target_compile_definitions(ShaderCompiler INTERFACE SHADERC_STATIC)
else()
  # Linux: distro-provided loader and shaderc. Keeping shaderc out of
  # FetchContent avoids an unpinned second layer of glslang/SPIRV dependencies.
  find_library(VULKAN_LOADER_LIBRARY vulkan REQUIRED)
  add_library(VulkanLoader UNKNOWN IMPORTED)
  set_target_properties(VulkanLoader PROPERTIES
    IMPORTED_LOCATION "${VULKAN_LOADER_LIBRARY}")

  find_path(SHADERC_INCLUDE_DIR shaderc/shaderc.hpp REQUIRED)
  find_library(SHADERC_LIBRARY NAMES shaderc_shared shaderc shaderc_combined REQUIRED)
  add_library(ShaderCompiler UNKNOWN IMPORTED)
  set_target_properties(ShaderCompiler PROPERTIES
    IMPORTED_LOCATION "${SHADERC_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${SHADERC_INCLUDE_DIR}")
endif()

# Treat third-party headers as system headers so their own warnings (VMA is the
# noisiest under clang-cl) are suppressed while our /W4 stays active for our code.
# Call this after every dependency (incl. stb) has been declared.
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
