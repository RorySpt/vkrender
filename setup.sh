#!/bin/sh
# Builds the third-party set vkengine consumes into binaries/third_party.
#
# A wrapper and nothing more: the work is in third_party/build.py, which setup.bat runs too,
# so the two platforms cannot drift apart. This file only locates an interpreter, because "python"
# is not guaranteed to be Python 3.
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

if command -v python3 >/dev/null 2>&1; then
    python=python3
elif command -v python >/dev/null 2>&1; then
    python=python
else
    echo "setup.sh: no Python interpreter found on PATH." >&2
    echo "  Install Python 3.8 or newer and run this again, or invoke the script directly:" >&2
    echo "    python3 third_party/build.py" >&2
    exit 1
fi

exec "$python" "$here/third_party/build.py" "$@"
