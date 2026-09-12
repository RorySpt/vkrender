cmake_minimum_required(VERSION 3.28)
project(vkengine VERSION 0.1.0 LANGUAGES C CXX)

option(VKENGINE_ENABLE_GPU_TESTS "Register tests that require a Vulkan device and display server" OFF)

# Build products land in the workspace layout the runtime searches its resources through:
# <root>/binaries/<platform>/<configure>/, with <root> three levels up. See src/core/paths.hpp.
# This is the arrangement Unreal uses (Engine/Binaries/<Platform>/UnrealEditor.exe) and for the same
# reasons: platforms and configurations coexist without being told apart by hand, a tool can locate a
# binary by rule instead of by configuration, and deleting the directory is a complete clean.
if(WIN32)
  set(_vkengine_platform_os "windows")
elseif(APPLE)
  set(_vkengine_platform_os "macos")
else()
  set(_vkengine_platform_os "linux")
endif()
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _vkengine_platform_arch)
if(_vkengine_platform_arch MATCHES "^(x86_64|amd64)$")
  set(_vkengine_platform_arch "x64")
elseif(_vkengine_platform_arch MATCHES "^(aarch64|arm64)$")
  set(_vkengine_platform_arch "arm64")
endif()
set(VKENGINE_PLATFORM_TAG "${_vkengine_platform_os}-${_vkengine_platform_arch}")

# ${CONFIG} is empty for a single-config generator that was not given CMAKE_BUILD_TYPE, which would
# otherwise collapse the path to .../binaries/<platform>/ and mix configurations together.
set(VKENGINE_OUTPUT_DIR
  "${CMAKE_SOURCE_DIR}/binaries/${VKENGINE_PLATFORM_TAG}/$<IF:$<BOOL:$<CONFIG>>,$<LOWER_CASE:$<CONFIG>>,release>")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${VKENGINE_OUTPUT_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${VKENGINE_OUTPUT_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${VKENGINE_OUTPUT_DIR}")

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
  src/scene/model_probe.cpp
  src/scene/cgltf_impl.cpp
  src/backend/pipeline.cpp
  src/backend/camera.cpp
  src/backend/scene.cpp
  src/backend/model.cpp
  src/backend/ibl.cpp
  src/backend/asset_job.cpp
  src/backend/vma.cpp
  src/passes/passes.cpp
  src/passes/deferred.cpp
  src/passes/forward.cpp
)

# src/ as an include root so headers are referenced as core/..., graph/...
target_include_directories(vkengine PRIVATE "${CMAKE_SOURCE_DIR}/src")
# The fetched vulkan-headers must win over anything the SDK or GLFW pulls in,
# so their include dir is forced to the front of the search path.
target_include_directories(vkengine BEFORE PRIVATE "${vulkan-headers_SOURCE_DIR}/include")

target_compile_definitions(vkengine PRIVATE
  # The source tree, as a resource root: a development build finds shaders/ and assets/ under it.
  # One root rather than one path per resource kind; see core/paths.hpp.
  VKENGINE_DEV_ROOT="${CMAKE_SOURCE_DIR}"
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
file(GLOB VKENGINE_SHADER_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/shaders/*.glsl")

add_executable(shader_check tools/shader_check.cpp)
target_include_directories(shader_check PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(shader_check PRIVATE VKENGINE_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders")
target_link_libraries(shader_check PRIVATE ShaderCompiler spdlog::spdlog)
vkengine_enable_warnings(shader_check)
vkengine_mark_system(spdlog::spdlog)

add_custom_target(shaders_check ALL
  COMMAND shader_check "${CMAKE_SOURCE_DIR}/shaders"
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

# The render-path and material-alpha rules are pure functions over the configuration, so they
# are tested without a device -- which matters most for the branches that only run on hardware
# that cannot do something.
add_executable(test_render_config
  tests/test_render_config.cpp
)
target_include_directories(test_render_config PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_render_config PRIVATE glm::glm)
vkengine_enable_warnings(test_render_config)
add_test(NAME render_config COMMAND test_render_config)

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
  src/scene/model_probe.cpp
  src/scene/cgltf_impl.cpp
)
target_include_directories(test_scene_file PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(test_scene_file PRIVATE glm::glm nlohmann_json cgltf)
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

  # The cull tests run the engine binary rather than linking it: what they assert -- the
  # per-frame counters, the depth and shadow dumps -- only exists once a frame has been
  # rendered. They take the binary as an argument, so they never have to guess a build
  # directory, and they return 77 (SKIP_RETURN_CODE) on a machine where the engine cannot start
  # at all, which is the difference between "no device here" and "the culling broke".
  #
  # cull_slots is the regression for the frame-slot seeding defect of stage 8: three runs that
  # end on three different slots must report the same decisions. Nothing else in the suite
  # could see that defect -- the rendered image was byte-identical -- so this is the only
  # automated check that would catch it coming back.
  add_executable(test_cull_counters
    tests/test_cull_counters.cpp
  )
  target_include_directories(test_cull_counters PRIVATE "${CMAKE_SOURCE_DIR}/src")
  vkengine_enable_warnings(test_cull_counters)
  add_dependencies(test_cull_counters vkengine)

  add_test(NAME cull_slots COMMAND test_cull_counters "$<TARGET_FILE:vkengine>" slots)
  add_test(NAME cull_guard COMMAND test_cull_counters "$<TARGET_FILE:vkengine>" guard)
  set_tests_properties(cull_slots cull_guard PROPERTIES TIMEOUT 600 LABELS "gpu;cull" SKIP_RETURN_CODE 77)

  # The ground truth, as a test: with the decisions and without them, the depth buffer and the
  # shadow map must be identical texel for texel, in four configurations, plus a sensitivity
  # control that must differ.
  add_executable(test_cull_ground_truth
    tests/test_cull_ground_truth.cpp
  )
  target_include_directories(test_cull_ground_truth PRIVATE "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(test_cull_ground_truth PRIVATE stb)
  vkengine_enable_warnings(test_cull_ground_truth)
  add_dependencies(test_cull_ground_truth vkengine)

  add_test(NAME cull_ground_truth COMMAND test_cull_ground_truth "$<TARGET_FILE:vkengine>")
  set_tests_properties(cull_ground_truth PROPERTIES TIMEOUT 900 LABELS "gpu;cull" SKIP_RETURN_CODE 77)

  # The motion vectors' ground truth: the same previous transform the certificate reads, seen
  # through its other reader. This is the regression for the part of the stage 8 defect no
  # depth or shadow comparison could observe.
  add_executable(test_motion_vectors
    tests/test_motion_vectors.cpp
  )
  target_include_directories(test_motion_vectors PRIVATE "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(test_motion_vectors PRIVATE stb)
  vkengine_enable_warnings(test_motion_vectors)
  add_dependencies(test_motion_vectors vkengine)

  add_test(NAME motion_vectors COMMAND test_motion_vectors "$<TARGET_FILE:vkengine>")
  set_tests_properties(motion_vectors PROPERTIES TIMEOUT 900 LABELS "gpu;cull" SKIP_RETURN_CODE 77)

  # Each dump switch, run once, with the validation verdict required to pass. A dump copied
  # from an image without the usage flag it needs is a validation error that the driver
  # usually hides -- two of the four had exactly that, and nothing was reading the verdict.
  add_executable(test_dump_flags
    tests/test_dump_flags.cpp
  )
  target_include_directories(test_dump_flags PRIVATE "${CMAKE_SOURCE_DIR}/src")
  vkengine_enable_warnings(test_dump_flags)
  add_dependencies(test_dump_flags vkengine)

  add_test(NAME dump_flags COMMAND test_dump_flags "$<TARGET_FILE:vkengine>")
  set_tests_properties(dump_flags PROPERTIES TIMEOUT 600 LABELS "gpu;validation" SKIP_RETURN_CODE 77)
endif()

# ---- Install / package ----
include(GNUInstallDirs)
install(TARGETS vkengine RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY shaders DESTINATION ${CMAKE_INSTALL_DATADIR}/vkengine)
install(DIRECTORY assets DESTINATION ${CMAKE_INSTALL_DATADIR}/vkengine)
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
