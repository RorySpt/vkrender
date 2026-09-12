# Adding a third-party dependency

vkengine consumes its dependencies; it does not acquire them. Adding one therefore touches two
places that are deliberately far apart:

| Where | What lives there |
|---|---|
| `third_party/` | how the set is **built** -- the manifest, the triplets, the overlay ports, `build.py` |
| `cmake/deps.cmake` | how the engine **consumes** it -- one target per package |

Nothing else is involved. There is no `find_package`, no `FetchContent` and no system package in the
path, so adding a dependency cannot make a configure reach the network or depend on what happens to
be installed on the machine. A configure that cannot find a package fails with the package's name
and the command that produces it.

## The five steps

### 1. Name the package in the manifest

`third_party/vcpkg.json`:

```json
"dependencies": [
  "cgltf",
  "new-library"
]
```

Use the **vcpkg port name** -- what `vcpkg search` prints. That name becomes the directory under
`binaries/third_party/<platform>/<configure>/`, and it is the second argument in step 3.

A feature set goes alongside it: `{ "name": "imgui", "features": ["glfw-binding"] }`. A package
the project only needs at build time takes `"host": true`.

### 2. Build it

```bash
setup.bat        # Windows
sh setup.sh      # Linux, macOS
```

The script installs the whole set -- not just the new package -- and redistributes it into the
layout the engine reads. vcpkg's binary cache makes this minutes the first time and seconds
afterwards.

Before going further, look at what arrived:

```
binaries/third_party/<platform>/debug/new-library/
  include/     headers
  lib/         archives, if the package has any
  bin/         runtime libraries, if the package has any
  share/       the package's own CMake config, if it has one
  license/     the copyright file
```

Two things are worth checking here rather than at link time: that `include/` holds what the source
will `#include`, and that `lib/` holds one archive per library (some packages install several).

### 3. Declare the target

`cmake/deps.cmake`, in the block at the bottom:

```cmake
vkengine_import_package(deps::new-library new-library)
```

The first argument is the name callers will use; the second is the package directory. They are
written out separately rather than derived from one another so that a mismatch is a typo you can
see rather than a rule you have to trust.

### 4. Link it

`CMakeLists.txt`:

```cmake
target_link_libraries(vkengine PRIVATE
  ...
  deps::new-library
)
```

### 5. Verify

```bash
cmake -S . -B build/check
cmake --build build/check
```

`vkengine_require_package` runs during the configure and fails there, by name, if the directory is
missing -- rather than letting the link fail later on an archive path. If the build does fail on an
undefined symbol, the package's own archive is probably not the whole library; see *The package
depends on another package* below.

## When one line is not enough

`vkengine_import_package` takes three optional lists. Each exists because a package needed it.

### Headers in a subdirectory

```cmake
vkengine_import_package(deps::vulkan-memory-allocator vulkan-memory-allocator
  EXTRA_INCLUDE_DIRS include/vma)
```

`include/` is added automatically; this adds a further directory under the package. VMA installs to
`include/vma/` while the project includes `<vk_mem_alloc.h>`, the spelling the library documents
for itself -- the extra directory reconciles the two without touching the source.

### The package depends on another package

```cmake
vkengine_import_package(deps::spdlog spdlog DEPENDS deps::fmt)
vkengine_import_package(deps::shaderc shaderc
  DEPENDS deps::glslang deps::spirv-tools deps::spirv-headers)
```

These relationships are recorded in each package's own CMake config, which this build does not read
(the config to read depends on a configuration that is not chosen until generate time). So they are
written out by hand, and the package is named in the manifest as well rather than relied on to
arrive transitively.

The symptom of a missing `DEPENDS` is an undefined symbol at link time: shaderc's archive holds only
the shaderc layer, and everything it calls into glslang and SPIRV-Tools comes from their own
packages.

### The package needs compile definitions

```cmake
vkengine_import_package(deps::shaderc shaderc DEFINITIONS SHADERC_STATIC)
```

Definitions belong here rather than at the call site because `deps::...` targets are aliases, and
CMake does not allow an alias to be modified. They are declared `INTERFACE`, so they reach whoever
links the target.

### The package is header-only

Nothing extra. With no `lib/` there is nothing to link, and the include directory is the whole
interface:

```cmake
vkengine_import_package(deps::stb stb)
vkengine_import_package(deps::cgltf cgltf)
vkengine_import_package(deps::nlohmann-json nlohmann-json)
```

### The package ships no CMake config

Also nothing extra. This build never reads a package's config, so whether upstream publishes one
makes no difference to how a package is declared -- only to what its target is called upstream,
which is a fact step 3 does not use.

### The upstream port is broken

Write an overlay port under `third_party/vcpkg-overlays/`, as `glm` has: a `portfile.cmake` that
does what upstream's does plus the fix, and a `vcpkg.json` naming the version it applies to. The
reason goes in the comment, quoting upstream's own error message where there is one.

Before doing this, check which of the two shapes the problem has. If it is an upstream bug that a
small patch fixes, an overlay port is right. If it is vcpkg's assumptions disagreeing with the
triplet, change the triplet instead -- see `third_party/README.md` for the case that went that way.

## How the engine refers to a package

Every package is exported as `deps::<package>`, named after its directory. That is the only name
call sites use.

The library's own target name -- `glm::glm`, `Vulkan::Loader`, `GPUOpen::VulkanMemoryAllocator` --
is deliberately not used, even though it is the name the library's documentation carries. Half
these packages have no such name to offer: `stb` and `cgltf` ship headers and no CMake config, and
shaderc's is the vcpkg-invented `unofficial::shaderc::shaderc`. A rule of "use the library's name"
would therefore have exceptions from the first line, and exceptions are what make a naming scheme
stop being predictable.

The name at a call site should say where the target came from, which is `cmake/deps.cmake`. A
caller asking for `deps::glfw3` is asking that file; nothing outside it needs to know that the
package is called `glfw3` while the library calls itself `glfw`.

## Removing a package

Reverse the same two steps: delete the line from `third_party/vcpkg.json` and the line from
`cmake/deps.cmake`, then run the setup script. The rebuilt tree drops the package's directory, and
a configure that still links it fails with the package's name.

Do not skip the rebuild: `build.py` rebuilds the output tree from scratch precisely so that a
package removed from the manifest cannot keep contributing files.

## Checklist

- [ ] Port name added to `third_party/vcpkg.json`, spelled as `vcpkg search` prints it
- [ ] `setup.bat` / `sh setup.sh` run, and the package directory looks right under
      `binaries/third_party/<platform>/debug/`
- [ ] One `vkengine_import_package(deps::<package> <package>)` line in `cmake/deps.cmake`
- [ ] `DEPENDS`, `EXTRA_INCLUDE_DIRS` or `DEFINITIONS` added if the package needs them
- [ ] `deps::<package>` linked from the targets that use it
- [ ] `cmake -S . -B build/check` and a build both clean
- [ ] If an overlay port was needed, the reason is in a comment beside it
