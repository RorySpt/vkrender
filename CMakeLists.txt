cmake_minimum_required(VERSION 3.28)
project(vkengine VERSION 0.1.0 LANGUAGES C CXX)

option(VKENGINE_ENABLE_GPU_TESTS "Register tests that require a Vulkan device and display server" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# clang-cl / MSVC: link the DLL C runtime (/MD, /MDd in debug) so all statically
# linked dependencies (shaderc_combined.lib) agree on one CRT.
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
endif()

include(cmake/compiler_warnings.cmake)
include(cmake/deps.cmake)

# vendored single-header libraries
add_library(stb INTERFACE)
target_include_directories(stb INTERFACE "${CMAKE_SOURCE_DIR}/third_party/stb")

# Dear ImGui (pinned commit) + GLFW/Vulkan backends
add_library(imgui STATIC
  third_party/imgui/imgui.cpp
  third_party/imgui/imgui_draw.cpp
  third_party/imgui/imgui_tables.cpp
  third_party/imgui/imgui_widgets.cpp
  third_party/imgui/imgui_impl_glfw.cpp
  third_party/imgui/imgui_impl_vulkan.cpp
)
target_include_directories(imgui PUBLIC "${CMAKE_SOURCE_DIR}/third_party/imgui")
target_compile_definitions(imgui PUBLIC GLFW_INCLUDE_VULKAN)
target_link_libraries(imgui PUBLIC glfw Vulkan::Headers VulkanLoader)

# cgltf: single-header glTF 2.0 loader
add_library(cgltf INTERFACE)
target_include_directories(cgltf INTERFACE "${CMAKE_SOURCE_DIR}/third_party/cgltf")

# nlohmann/json: vendored single header (MIT). Several targets need it (the engine
# and the device-free scene tests), and the header is self-contained, so it is an
# INTERFACE target rather than a FetchContent dependency -- which also keeps the
# build offline, like stb and ImGui.
add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json INTERFACE "${CMAKE_SOURCE_DIR}/third_party/nlohmann")

# third-party headers are treated as system so their warnings stay out of /W4
foreach(_dep Vulkan::Headers VulkanLoader ShaderCompiler glfw VulkanMemoryAllocator glm::glm spdlog::spdlog stb imgui cgltf nlohmann_json)
  vkengine_mark_system(${_dep})
endforeach()

add_executable(vkengine
  src/main.cpp
  src/core/app.cpp
  src/core/paths.cpp
  src/core/vk_context.cpp
  src/core/swapchain.cpp
  src/core/renderer.cpp
  src/core/screenshot.cpp
  src/rhi/resource_pool.cpp
  src/rhi/texture.cpp
  src/graph/render_graph.cpp
  src/scene/scene_data.cpp
  src/scene/scene_builder.cpp
  src/scene/scene_file.cpp
  src/scene/scene_manager.cpp
  src/backend/pipeline.cpp
  src/backend/camera.cpp
  src/backend/scene.cpp
  src/backend/model.cpp
  src/backend/ibl.cpp
  src/backend/asset_job.cpp
  src/backend/vma.cpp
  src/passes/passes.cpp
)

# src/ as an include root so headers are referenced as core/..., graph/...
target_include_directories(vkengine PRIVATE "${CMAKE_SOURCE_DIR}/src")
# The fetched vulkan-headers must win over anything the SDK or GLFW pulls in,
# so their include dir is forced to the front of the search path.
target_include_directories(vkengine BEFORE PRIVATE "${vulkan-headers_SOURCE_DIR}/include")

target_compile_definitions(vkengine PRIVATE
  VKENGINE_DEV_SHADER_DIR="${CMAKE_SOURCE_DIR}/src/shaders"
  VKENGINE_DEV_SHADER_CACHE_DIR="${CMAKE_BINARY_DIR}/shader_cache"
  VKENGINE_DEV_ASSET_DIR="${CMAKE_SOURCE_DIR}/third_party/assets"
  GLFW_INCLUDE_VULKAN
)

target_link_libraries(vkengine PRIVATE
  Vulkan::Headers
  VulkanLoader
  ShaderCompiler
  glfw
  VulkanMemoryAllocator
  glm::glm
  spdlog::spdlog
  stb
  imgui
  cgltf
  nlohmann_json
)

vkengine_enable_warnings(vkengine)

# ---- Shader validation ----
# Shaders are compiled at runtime by shaderc, so without this target a GLSL syntax
# or type error stays invisible until the application launches. `shaders_check`
# compiles every source with the same target environment the renderer uses and
# fails the build on the first error. The shader list lives in the tool; the glob
# makes any new file part of the target's dependencies.
file(GLOB VKENGINE_SHADER_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/shaders/*.glsl")

add_executable(shader_check tools/shader_check.cpp)
target_include_directories(shader_check PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(shader_check PRIVATE VKENGINE_SHADER_DIR="${CMAKE_SOURCE_DIR}/src/shaders")
target_link_libraries(shader_check PRIVATE ShaderCompiler spdlog::spdlog)
vkengine_enable_warnings(shader_check)
vkengine_mark_system(spdlog::spdlog)

add_custom_target(shaders_check ALL
  COMMAND shader_check "${CMAKE_SOURCE_DIR}/src/shaders"
  DEPENDS shader_check ${VKENGINE_SHADER_SOURCES}
  COMMENT "Validating GLSL shaders"
  VERBATIM)

# ---- Tests ----
enable_testing()

add_executable(test_math
  tests/test_math.cpp
)
target_include_directories(test_math PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_math PRIVATE glm::glm)
vkengine_enable_warnings(test_math)
add_test(NAME math COMMAND test_math)

add_executable(test_aliasing
  tests/test_aliasing.cpp
)
target_include_directories(test_aliasing PRIVATE "${CMAKE_SOURCE_DIR}/src")
vkengine_enable_warnings(test_aliasing)
add_test(NAME aliasing COMMAND test_aliasing)

add_executable(test_graph_compiler
  tests/test_graph_compiler.cpp
)
target_include_directories(test_graph_compiler PRIVATE "${CMAKE_SOURCE_DIR}/src")
vkengine_enable_warnings(test_graph_compiler)
add_test(NAME graph_compiler COMMAND test_graph_compiler)

add_executable(test_subresource
  tests/test_subresource.cpp
)
target_include_directories(test_subresource PRIVATE "${CMAKE_SOURCE_DIR}/src")
vkengine_enable_warnings(test_subresource)
add_test(NAME subresource COMMAND test_subresource)
add_executable(test_barrier_rules
  tests/test_barrier_rules.cpp
)
target_include_directories(test_barrier_rules PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_barrier_rules PRIVATE Vulkan::Headers VulkanMemoryAllocator glm::glm)
vkengine_enable_warnings(test_barrier_rules)
add_test(NAME barrier_rules COMMAND test_barrier_rules)

# The scene IR and its builders are device-free by design, so their test links
# neither Vulkan nor VMA -- only glm. The sources are compiled into the test rather
# than into a shared library: the two files are small, and a library would need an
# include-path and warning setup of its own for one consumer.
add_executable(test_scene_builder
  tests/test_scene_builder.cpp
  src/scene/scene_data.cpp
  src/scene/scene_builder.cpp
)
target_include_directories(test_scene_builder PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_scene_builder PRIVATE glm::glm)
vkengine_enable_warnings(test_scene_builder)
add_test(NAME scene_builder COMMAND test_scene_builder)

# Scene files and the runtime representation, also device-free: JSON in, SceneData
# out, SceneData in, runtime instance list out.
add_executable(test_scene_file
  tests/test_scene_file.cpp
  src/scene/scene_data.cpp
  src/scene/scene_builder.cpp
  src/scene/scene_file.cpp
  src/scene/scene_manager.cpp
)
target_include_directories(test_scene_file PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_scene_file PRIVATE glm::glm nlohmann_json)
vkengine_enable_warnings(test_scene_file)
add_test(NAME scene_file COMMAND test_scene_file)

# The PNG writer is verified by decoding its output with stb_image, an independent
# decoder: the test target links stb rather than sharing the engine's encoder.
add_executable(test_screenshot
  tests/test_screenshot.cpp
  src/core/screenshot.cpp
)
target_include_directories(test_screenshot PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_screenshot PRIVATE spdlog::spdlog stb)
vkengine_enable_warnings(test_screenshot)
add_test(NAME screenshot COMMAND test_screenshot)

if(VKENGINE_ENABLE_GPU_TESTS)
  add_test(NAME validation_smoke COMMAND vkengine --smoke-test)
  set_tests_properties(validation_smoke PROPERTIES TIMEOUT 120 LABELS "gpu;validation")
endif()

# ---- Install / package ----
include(GNUInstallDirs)
install(TARGETS vkengine RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY src/shaders DESTINATION ${CMAKE_INSTALL_DATADIR}/vkengine)
install(DIRECTORY third_party/assets DESTINATION ${CMAKE_INSTALL_DATADIR}/vkengine)
install(FILES README.md docs/architecture.md docs/scene_architecture.md DESTINATION ${CMAKE_INSTALL_DOCDIR})

set(CPACK_PACKAGE_NAME "vkengine")
set(CPACK_PACKAGE_VENDOR "vkengine contributors")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_FILE_NAME "vkengine-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
if(WIN32)
  set(CPACK_GENERATOR ZIP)
else()
  set(CPACK_GENERATOR TGZ)
endif()
include(CPack)
