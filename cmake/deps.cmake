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

# --- vulkan-headers (KhronosGroup/Vulkan-Headers, tag vulkan-sdk-1.4.328.1) ---
FetchContent_Declare(vulkan-headers
  URL "file://${VKENGINE_DEPS_CACHE}/vulkan-headers.tar.gz"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(vulkan-headers)

# --- GLFW ---
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
  URL "file://${VKENGINE_DEPS_CACHE}/glfw.tar.gz"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(glfw)

# --- Vulkan Memory Allocator (header-only, INTERFACE target VulkanMemoryAllocator) ---
FetchContent_Declare(VulkanMemoryAllocator
  URL "file://${VKENGINE_DEPS_CACHE}/VMA.tar.gz"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(VulkanMemoryAllocator)
target_compile_definitions(VulkanMemoryAllocator INTERFACE VMA_STATIC_VULKAN_FUNCTIONS=1)

# --- glm ---
FetchContent_Declare(glm
  URL "file://${VKENGINE_DEPS_CACHE}/glm.tar.gz"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(glm)

# --- spdlog ---
set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(spdlog
  URL "file://${VKENGINE_DEPS_CACHE}/spdlog.tar.gz"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(spdlog)

# --- Vulkan loader + shader compiler ---
if(WIN32)
  # Link the loader and shaderc from the LunarG Vulkan SDK. The SDK ships MSVC-ABI
  # static libs (vulkan-1.lib, shaderc_combined.lib) that are link-compatible with
  # clang-cl, avoiding a from-source build of shaderc and its transitive fetches.
  set(VK_SDK_ROOT "$ENV{VULKAN_SDK}")
  if(NOT VK_SDK_ROOT)
    message(FATAL_ERROR "VULKAN_SDK is not set. Install the LunarG Vulkan SDK or set the VULKAN_SDK environment variable.")
  endif()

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
  # Linux: system loader (libvulkan.so) + shaderc built from source.
  find_library(VULKAN_LOADER_LIBRARY vulkan REQUIRED)
  add_library(VulkanLoader UNKNOWN IMPORTED)
  set_target_properties(VulkanLoader PROPERTIES
    IMPORTED_LOCATION "${VULKAN_LOADER_LIBRARY}")

  set(SHADERC_SKIP_TESTS ON CACHE BOOL "" FORCE)
  set(SHADERC_SKIP_EXAMPLES ON CACHE BOOL "" FORCE)
  FetchContent_Declare(shaderc
    GIT_REPOSITORY https://github.com/google/shaderc
    GIT_TAG v2026.3
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(shaderc)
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
