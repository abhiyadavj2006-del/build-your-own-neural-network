#!/bin/sh
# build.sh -- build the optional C matmul accelerator.
#
#   sh src/accel/build.sh        (or ./build.sh from inside src/accel/)
#
# Compiles src/accel/matmul.c into a plain shared library
# src/accel/_matmul.so, called from Python via ctypes (stdlib only).
# No CPython headers are needed.
#
# The .so is a BUILD ARTIFACT, not source: it must never be
# committed or reported as a deliverable. Add it to .gitignore
# (e.g. a line "src/accel/*.so") before pushing.
#
# Prints a clear success/failure message and exits non-zero on
# failure. Safe to re-run; the build is idempotent.

set -u

# Resolve the directory this script lives in, so it works from anywhere.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SRC="$SCRIPT_DIR/matmul.c"
OUT="$SCRIPT_DIR/_matmul.so"

CC=${CC:-cc}
CFLAGS="-O3 -fPIC -shared -std=c99 -Wall -Wextra"

if [ ! -f "$SRC" ]; then
    echo "build.sh: FAIL -- source not found: $SRC" >&2
    exit 1
fi

if ! command -v "$CC" >/dev/null 2>&1; then
    echo "build.sh: FAIL -- C compiler '$CC' not found on PATH" >&2
    exit 1
fi

echo "build.sh: compiling $SRC with $CC $CFLAGS"
# shellcheck disable=SC2086
if $CC $CFLAGS "$SRC" -o "$OUT"; then
    echo "build.sh: OK -- built $OUT"
    ls -l "$OUT"
    exit 0
else
    echo "build.sh: FAIL -- compilation failed (see errors above)" >&2
    echo "build.sh: the pure-Python implementation remains the default;" \
         "nothing else is affected." >&2
    exit 1
fi
