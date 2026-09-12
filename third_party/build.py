#!/usr/bin/env python3
"""Builds the third-party set into binaries/third_party/<platform>/<configure>/<package>/.

vkengine never runs vcpkg. It consumes an installed tree, and this script is the only thing that
produces one. The split exists because the two tools want opposite layouts:

  * vcpkg installs into one merged root per triplet, with the two configurations nested inside it
    (lib/ for release, debug/lib/ for debug). That is what its own CMake toolchain file consumes.
  * vkengine consumes <root>/<configure>/<package>/{include,lib,bin,license}: one directory per
    package, with the configuration named by the path, so that a single configure step of a
    multi-config generator can reach both trees.

So this installs once -- one triplet with no VCPKG_BUILD_TYPE, which is what makes vcpkg build both
configurations and record them in one place -- and then redistributes the files into the layout
above.

One install rather than one per configuration is not only fewer solves. vcpkg's "vulkan" port
passes its detection output to CMake through OPTIONS_RELEASE and then include()s that file
unconditionally, so a release-less triplet cannot build it at all; building both configurations
together sidesteps a defect that would otherwise need an overlay port.

The package boundaries are not guessed. vcpkg records the exact file list of every installed
package in <stage>/vcpkg/info/<package>_<version>_<triplet>.list, and that file is what this reads.

Run it through setup.bat or setup.sh, which only locate a Python interpreter; this script is the
whole of the work and is the same on every platform.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

MINIMUM_PYTHON = (3, 8)

# Headers, CMake package configs and licences do not vary by configuration, so vcpkg keeps them
# outside the debug/ subtree. They are copied into both trees, because each of those trees is meant
# to be a complete, self-sufficient package directory.
SHARED_PREFIXES = ("include/", "share/", "tools/")

# Packages that legitimately ship no headers: a loader is an import library and a stub adds none.
NO_HEADERS_EXPECTED = ("vcpkg-", "vulkan-loader", "vulkan")


def platform_names() -> Tuple[str, str]:
    """Returns (platform tag, vcpkg triplet), both derived from the machine this runs on.

    The platform tag mirrors VKENGINE_PLATFORM_TAG in CMakeLists.txt and must keep mirroring it:
    the build and the runtime both derive their paths from it. Keep the two in step.
    """
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        arch = "x64"
    elif machine in ("aarch64", "arm64"):
        arch = "arm64"
    else:
        raise SystemExit("setup: unsupported architecture: {}".format(machine))

    system = platform.system()
    if system == "Windows":
        os_tag, triplet_os = "windows", "windows"
    elif system == "Darwin":
        os_tag, triplet_os = "macos", "osx"
    elif system == "Linux":
        os_tag, triplet_os = "linux", "linux"
    else:
        raise SystemExit("setup: unsupported platform: {}".format(system))

    return "{}-{}".format(os_tag, arch), "{}-{}-static-md".format(arch, triplet_os)


def find_vcpkg(explicit: Optional[str]) -> Path:
    root = explicit or os.environ.get("VCPKG_ROOT")
    if not root:
        raise SystemExit(
            "setup: VCPKG_ROOT is not set and --vcpkg-root was not given.\n"
            "  vcpkg builds the third-party set; vkengine itself never runs it.\n"
            "  Set VCPKG_ROOT to a vcpkg checkout, or pass --vcpkg-root."
        )
    executable = Path(root) / ("vcpkg.exe" if platform.system() == "Windows" else "vcpkg")
    if not executable.is_file():
        raise SystemExit("setup: vcpkg not found at '{}'".format(executable))
    return executable


def install(vcpkg: Path, triplet: str, stage: Path, manifest: Path, triplets: Path, overlays: Path) -> None:
    # A stale staging tree would let a package that is no longer in the manifest keep contributing
    # files, so it is removed rather than reused.
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    print()
    print("=== installing {} (both configurations) ===".format(triplet))
    # Options and their values go in as separate arguments, the form vcpkg's own documentation
    # uses. Both spellings work; this one keeps the paths out of anything that might be re-parsed.
    command = [
        str(vcpkg),
        "install",
        "--triplet", triplet,
        "--overlay-triplets", str(triplets),
        "--overlay-ports", str(overlays),
        "--x-manifest-root", str(manifest),
        "--x-install-root", str(stage),
        "--no-print-usage",
    ]
    # vcpkg writes to the same stdout from a child process, so anything still buffered here would
    # surface after its output.
    sys.stdout.flush()
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit("setup: vcpkg install failed for {} (exit {})".format(triplet, result.returncode))


def place(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def split(stage: Path, triplet: str, tp_root: Path) -> List[Tuple[str, int, int, int, int, bool]]:
    triplet_root = stage / triplet
    info = stage / "vcpkg" / "info"
    if not info.is_dir():
        raise SystemExit("setup: no install records at '{}' -- run without --skip-install first.".format(info))

    # Rebuilt from scratch so that dropping a package from the manifest drops it here too.
    for config in ("debug", "release"):
        target = tp_root / config
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)

    print()
    print("=== splitting into {}/<configure>/<package> ===".format(tp_root))
    summary = []

    # The suffix already ends in .list; it is both the glob tail and what is trimmed to recover the
    # package name, so the two cannot disagree about what a record file is called.
    suffix = "_{}.list".format(triplet)
    for record in sorted(info.glob("*" + suffix)):
        # <package>_<version>_<triplet>.list. vcpkg package names use '-' rather than '_', so the
        # first underscore ends the name and everything up to the triplet is the version.
        package = record.name[: -len(suffix)].split("_", 1)[0]

        counts = {"include": 0, "lib": 0, "bin": 0, "share": 0}
        licence_seen = False

        for line in record.read_text(encoding="utf-8").splitlines():
            rel = line.strip()
            if not rel:
                continue
            if rel.startswith(triplet + "/"):
                rel = rel[len(triplet) + 1 :]
            if rel.endswith("/"):
                continue

            is_debug = rel.startswith("debug/")
            if is_debug:
                rel = rel[len("debug/") :]
                targets = ["debug"]
            else:
                targets = ["release"]
                if rel.startswith(SHARED_PREFIXES):
                    targets.append("debug")

            source = triplet_root / ("debug/" + rel if is_debug else rel)
            if not source.is_file():
                continue

            for config in targets:
                place(source, tp_root / config / package / rel)

            top = rel.split("/")[0]
            if top in counts:
                counts[top] += 1
            if rel == "share/{}/copyright".format(package):
                licence_seen = True

        # The licence vcpkg installs stays where it is, and is also placed where a reader of this
        # tree would look for it.
        if licence_seen:
            for config in ("debug", "release"):
                source = tp_root / config / package / "share" / package / "copyright"
                place(source, tp_root / config / package / "license" / "copyright")

        if counts["include"] == 0 and not package.startswith(NO_HEADERS_EXPECTED):
            print("warning: {} has no include/ -- nothing can be compiled against it".format(package), file=sys.stderr)

        summary.append((package, counts["include"], counts["lib"], counts["bin"], counts["share"], licence_seen))

    return summary


def report(summary: List[Tuple[str, int, int, int, int, bool]]) -> None:
    header = ("Package", "Include", "Lib", "Bin", "Share", "License")
    rows = [(name, str(inc), str(lib), str(binary), str(share), "1" if lic else "0")
            for name, inc, lib, binary, share, lic in summary]
    widths = [max(len(header[i]), *(len(row[i]) for row in rows)) if rows else len(header[i]) for i in range(len(header))]

    def line(cells: Tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()

    print(line(header))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(line(row))
    print()


def main(argv: Optional[List[str]] = None) -> int:
    if sys.version_info < MINIMUM_PYTHON:
        raise SystemExit("setup: Python {} or newer is required, found {}.{}.{}".format(
            ".".join(str(part) for part in MINIMUM_PYTHON), *sys.version_info[:3]))

    parser = argparse.ArgumentParser(
        prog="setup",
        description="Build the third-party set vkengine consumes into binaries/third_party.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Usually invoked as setup.bat (Windows) or ./setup.sh (Linux, macOS).")
    parser.add_argument("--vcpkg-root", metavar="DIR",
                        help="vcpkg checkout to build with; defaults to $VCPKG_ROOT")
    parser.add_argument("--skip-install", action="store_true",
                        help="re-split an existing staging tree instead of invoking vcpkg")
    parser.add_argument("--keep-stage", action="store_true",
                        help="keep the staging tree, which --skip-install needs and nothing else does")
    args = parser.parse_args(argv)

    # Everything this script reads sits beside it: the manifest, the triplets and the overlay ports
    # are all "how the dependency set is built", as opposed to cmake/deps.cmake, which is "how the
    # engine consumes it". Only the output leaves this directory.
    here = Path(__file__).resolve().parent
    repo = here.parent
    manifest = here
    triplets = here / "triplets"
    overlays = here / "vcpkg-overlays"

    platform_tag, triplet = platform_names()
    tp_root = repo / "binaries" / "third_party" / platform_tag
    stage = repo / "binaries" / "third_party" / "_stage"

    vcpkg = find_vcpkg(args.vcpkg_root)
    print("third-party root : {}".format(tp_root))
    print("triplet          : {}".format(triplet))
    print("vcpkg            : {}".format(vcpkg))

    os.environ.setdefault("VCPKG_DISABLE_METRICS", "1")

    if not args.skip_install:
        install(vcpkg, triplet, stage, manifest, triplets, overlays)

    summary = split(stage, triplet, tp_root)
    report(summary)

    # The staging tree is a complete second copy of every package -- a couple of gigabytes -- with no
    # further use once the files above have been placed. vcpkg's binary cache is what makes
    # discarding it cheap: a later run reinstalls from the cache in seconds instead of rebuilding.
    if not args.keep_stage and stage.exists():
        shutil.rmtree(stage)
        print("Removed the staging tree (pass --keep-stage to keep it for --skip-install).")

    print("Done. Consume from {}/<configure>/<package>/.".format(tp_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
