#!/bin/bash

# Builds and tests BLIS with CMake and the MSYS2 UCRT64 gcc toolchain. The
# Windows CircleCI job runs it from the source root through MSYS2 bash, so
# PowerShell hands bash only plain arguments and no quoted command string.
#
# Usage: ci/do_windows_ucrt64.sh build <config> <thr> <lib_type>
#        ci/do_windows_ucrt64.sh test
#   lib_type: static or shared (the other library type is turned off).

# Set PATH first: bash started from PowerShell does not have the MSYS2 and
# UCRT64 tools on PATH.
export PATH=/ucrt64/bin:/usr/bin:/bin:$PATH

set -eo pipefail

case "$1" in
    build)
        CONFIG=$2
        THR=$3
        case "$4" in
            static) LT=-DBLIS_ENABLE_SHARED=OFF ;;
            shared) LT=-DBLIS_ENABLE_STATIC=OFF ;;
            *) echo "Unknown lib_type '$4' (expected static or shared)." >&2; exit 1 ;;
        esac
        cmake -S . -B _build -G Ninja -DBLIS_CONFIG="$CONFIG" -DBLIS_THREADING="$THR" -DBLIS_ENABLE_CBLAS=ON "$LT"
        cmake --build _build -j 4
        ;;
    test)
        # The BLAS drivers run first, before the DLL dir goes on PATH: each test
        # puts the shared library's dir on PATH itself.
        ctest --test-dir _build -L blastest --output-on-failure
        # The testsuite needs the DLL (shared builds) on PATH.
        export PATH=$PWD/_build/lib:$PATH
        cd _build
        ctest -R blis-test-fast -V | tee output.testsuite
        ;;
    *)
        echo "usage: $0 build <config> <thr> <lib_type> | test" >&2
        exit 1
        ;;
esac
