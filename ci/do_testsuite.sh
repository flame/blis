#!/bin/bash

set -eo pipefail
set -x

# This script runs the BLIS testsuite variants and the BLAS test drivers
# through ctest. Run it from the CMake build directory.
#
# Usage: ci/do_testsuite.sh <test> [thr]
#   test: fast, md, salt, 1 (full testsuite), all, or 0 (run nothing).
#         Case-insensitive: CI passes lowercase, master's make CI used uppercase.
#   thr:  comma-separated threading implementations (e.g. openmp,pthreads);
#         the fast testsuite is rerun once per implementation.
#
# Every ctest call uses --no-tests=error so that a test-name or label that
# matches nothing fails instead of passing vacuously.

TEST=$(echo "$1" | tr '[:lower:]' '[:upper:]')
THR=$2

# Source tree root, derived from this script's location (as in do_sde.sh).
DIST_PATH=$(cd "$(dirname "$0")/.." && pwd)

case "$TEST" in
    0)
        echo "TEST=0: not running any tests."
        exit 0
        ;;
    FAST|MD|SALT|1|ALL) ;;
    *)
        echo "Unknown test selection '$1' (expected fast, md, salt, 1, all or 0)." >&2
        exit 1
        ;;
esac

export BLIS_JC_NT=1
export BLIS_IC_NT=2
export BLIS_JR_NT=1
export BLIS_IR_NT=1
export BLIS_THREAD_IMPL="single"

if [ "$TEST" = "FAST" -o "$TEST" = "ALL" ]; then
    ctest --no-tests=error -R '^blis-test-fast$' -V | tee output.testsuite
    $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
    mv output.testsuite output.testsuite.fast-single

    for impl in $(echo "$THR" | tr , ' '); do
        case "$impl" in
            none|single) continue ;;
        esac
        export BLIS_THREAD_IMPL="$impl"
        ctest --no-tests=error -R '^blis-test-fast$' -V | tee output.testsuite
        $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
        mv output.testsuite output.testsuite.fast-$impl
    done
    export BLIS_THREAD_IMPL="single"
fi

if [ "$TEST" = "MD" -o "$TEST" = "ALL" ]; then
    ctest --no-tests=error -R '^blis-test-mixed$' -V | tee output.testsuite
    $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
    mv output.testsuite output.testsuite.mixed
fi

if [ "$TEST" = "SALT" -o "$TEST" = "ALL" ]; then
    # Disable multithreading within BLIS.
    export BLIS_JC_NT=1 BLIS_IC_NT=1 BLIS_JR_NT=1 BLIS_IR_NT=1
    ctest --no-tests=error -R '^blis-test-salt$' -V | tee output.testsuite
    $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
    mv output.testsuite output.testsuite.salt
fi

if [ "$TEST" = "1" -o "$TEST" = "ALL" ]; then
    ctest --no-tests=error -R '^blis-test-full$' -V | tee output.testsuite
    $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
    mv output.testsuite output.testsuite.full
fi

# BLAS test drivers. Each ctest test (cmake/BlisRunBlastest.cmake) runs one
# driver in its own scratch directory and fails on its "****"/FAIL markers, so
# blastest/check-blastest.sh (which greps ./out.* in the cwd) is not used here.
export BLIS_THREAD_IMPL="single"
ctest --no-tests=error -L '^blastest$' -V | tee output.testsuite.blastest

pwd
ls -lh output.testsuite*
