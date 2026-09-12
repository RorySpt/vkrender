# The platform tag that names a directory under binaries/.
#
# One spelling for the same idea in two places: the engine's own products
# (binaries/<tag>/<configure>/) and the prebuilt third-party packages it consumes
# (binaries/third_party/<tag>/<configure>/). A tool that has to find either can build the path
# from this and nothing else -- which is the point of naming them the same way.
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
