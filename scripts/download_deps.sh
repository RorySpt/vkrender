#!/usr/bin/env bash
# Pre-downloads the pinned third-party dependencies into third_party/downloads/.
#
# On this machine `git clone` to github.com is broken (the local proxy drops the
# TLS handshake), so FetchContent cannot use GIT_REPOSITORY. Dependencies are
# fetched here as tarballs over plain HTTPS and handed to FetchContent via
# file:// URLs in cmake/deps.cmake. On a machine where git works this script is
# not strictly required, but the URLs also serve as the canonical pin list.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="$ROOT/third_party/downloads"
STB_DIR="$ROOT/third_party/stb"
mkdir -p "$CACHE" "$STB_DIR"

download() { # name owner/repo tag
  local name="$1" repo="$2" tag="$3"
  [ -f "$CACHE/$name" ] && { echo "cached   $name"; return 0; }
  local n
  for n in 1 2 3 4; do
    echo "fetching $name (attempt $n) ..."
    if curl -sL --max-time 240 -o "$CACHE/$name" "https://api.github.com/repos/$repo/tarball/$tag"; then
      local sz
      sz="$(stat -c%s "$CACHE/$name" 2>/dev/null || echo 0)"
      if [ "$sz" -gt 1000 ]; then
        echo "ok       $name ($((sz / 1024)) KiB)"
        return 0
      fi
      rm -f "$CACHE/$name"
    fi
    sleep 2
  done
  echo "GAVE UP  $name" >&2
  return 1
}

download vulkan-headers.tar.gz KhronosGroup/Vulkan-Headers vulkan-sdk-1.4.328.1
download glfw.tar.gz          glfw/glfw                        3.4
download VMA.tar.gz           GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator v3.2.1
download glm.tar.gz           g-truc/glm                       1.0.1
download spdlog.tar.gz        gabime/spdlog                    v1.17.0

if [ ! -f "$STB_DIR/stb_image.h" ]; then
  echo "fetching stb_image.h ..."
  curl -sL --max-time 60 -o "$STB_DIR/stb_image.h" \
    "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h"
fi

echo "dependencies ready in $CACHE"
