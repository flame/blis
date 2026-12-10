#!/bin/bash

set -eo pipefail
set -x

# Builds and runs test/level0 against an installed BLIS, from the current
# (build) directory. CI runs this from the CMake build directory after
# `cmake --install`.
#
# Source tree root, derived from this script's location.
DIST_PATH=$(cd "$(dirname "$0")/.." && pwd)

# Install prefix of the BLIS to test. Defaults to where CI installs it
# (-DCMAKE_INSTALL_PREFIX=$PWD/_install at the source root).
BLIS_INSTALL_PATH=${BLIS_INSTALL_PATH:-$DIST_PATH/_install}
BLIS_INSTALL_PATH=$(cd "$BLIS_INSTALL_PATH" && pwd)

SRC_L0=$DIST_PATH/test/level0
if [ ! -f "$SRC_L0/Makefile" ]; then
    echo "level0 sources not found in $SRC_L0" >&2
    exit 1
fi
if [ ! -f "$BLIS_INSTALL_PATH/share/blis/common.mk" ]; then
    echo "No installed BLIS (share/blis/common.mk) under $BLIS_INSTALL_PATH" >&2
    exit 1
fi

# Link the sources into the build directory so objects stay out of the
# source tree. Absolute targets, so the links are valid from any cwd.
mkdir -p test/level0
for f in "$SRC_L0"/*; do
    ln -sf "$f" test/level0/
done

cd test/level0
make -j2 BLIS_INSTALL_PATH="$BLIS_INSTALL_PATH"

./test_l0.x
