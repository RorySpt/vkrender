# Third-party dependencies

This directory is the **producing** side of vkengine's dependencies: everything needed to build
the set. The **consuming** side is `cmake/deps.cmake`, and the artefacts this produces land in
`binaries/third_party/`. Nothing here is read while building the engine.

```
third_party/
  vcpkg.json          the set: which packages, which features
  triplets/           static libraries, dynamic CRT, one per platform
  vcpkg-overlays/     ports that need a local fix, each with the reason beside it
  build.py            installs the set and redistributes it into the consumed layout
```

## Adding a package

See [docs/adding_dependencies.md](../docs/adding_dependencies.md): the five steps, the cases that
need more than one line in `cmake/deps.cmake`, and the naming rule call sites follow.

## Building

```
setup.bat                    # Windows
sh setup.sh                  # Linux, macOS
sh setup.sh --skip-install   # re-split an existing staging tree
```

Both entry points only locate a Python 3.8+ interpreter; `build.py` is the whole of the work and
is the same on every platform. vcpkg must be reachable through `VCPKG_ROOT` or `--vcpkg-root`;
**it is required here and nowhere else** -- building the engine never invokes it.

## Why this is not under cmake/

The two halves of dependency handling run at different times, need different tools and are read
by different people. `cmake/deps.cmake` is part of building vkengine: it is evaluated on every
configure and must work with nothing but a compiler. Everything in this directory is part of
building the *dependencies*: it needs vcpkg, it touches the network, and it is run when a library
is upgraded rather than when the engine changes. Keeping them in one directory would put the
package manager back in the configure path, which is the arrangement this split exists to avoid.

## Layout of the output

vcpkg and vkengine want opposite shapes, and `build.py` is the translation between them. vcpkg
installs one merged root per triplet with the configurations nested inside it (`lib/` for release,
`debug/lib/` for debug); the engine reads one directory per package with the configuration in the
path, so a single configure of a multi-config generator can reach both:

```
binaries/third_party/<platform>/
  debug/<package>/{include,lib,bin,share,license}
  release/<package>/{include,lib,bin,share,license}
```

The package boundaries are not guessed. vcpkg records the exact file list of every installed
package under `<staging>/vcpkg/info/`, and that is what `build.py` reads.

## Overlay ports

Two vcpkg ports needed a local fix, and only one is still carried here:

- `glm` -- upstream installs the library and its CMake config but **not the headers** when
  `GLM_BUILD_LIBRARY=ON`, so the package cannot be compiled against. `portfile.cmake` installs
  them, with the warning vcpkg itself prints quoted in the comment.

The other one did not need a port. vcpkg's `vulkan` port passes its detection output to CMake
through `OPTIONS_RELEASE` and then `include()`s that file unconditionally, so a triplet that
builds only one configuration cannot build it at all. Building both configurations in a single
triplet avoids the defect entirely, which is why the triplets here set no `VCPKG_BUILD_TYPE`.

Before adding a port here, check whether the problem is one of these two shapes: an upstream bug
that a small patch fixes, or a mismatch between vcpkg's assumptions and the triplet. Only the
first belongs in `vcpkg-overlays/`.
