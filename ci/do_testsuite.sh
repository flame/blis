#!/bin/bash

set -eo pipefail
set -x

# This script runs BLIS testsuite variants.
# It detects whether the build was done with make (Makefile) or cmake (Ninja)
# and uses the appropriate commands.

TEST=$1
THR=$2
DIST_PATH=..

export BLIS_JC_NT=1
export BLIS_IC_NT=2
export BLIS_JR_NT=1
export BLIS_IR_NT=1
export BLIS_THREAD_IMPL="single"

if [ "$TEST" = "FAST" -o "$TEST" = "ALL" ]; then
    ctest -R blis-test-fast -V | tee output.testsuite
    $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
	mv output.testsuite output.testsuite.fast-single

    for impl in $(echo $THR | sed 's/none//' | tr , ' '); do
        export BLIS_THREAD_IMPL="$impl"
        ctest -R blis-test-fast -V | tee output.testsuite
        $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
		mv output.testsuite output.testsuite.fast-$impl
    done
fi

if [ "$TEST" = "MD" -o "$TEST" = "ALL" ]; then
    ctest -R blis-test-mixed -V | tee output.testsuite
    $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
	mv output.testsuite output.testsuite.fast-single
fi

if [ "$TEST" = "SALT" -o "$TEST" = "ALL" ]; then
    # Disable multithreading within BLIS.
    export BLIS_JC_NT=1 BLIS_IC_NT=1 BLIS_JR_NT=1 BLIS_IR_NT=1
    ctest -R blis-test-salt -V | tee output.testsuite
    $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
fi

if [ "$TEST" = "1" -o "$TEST" = "ALL" ]; then
    ctest -R blis-test-full -V | tee output.testsuite
    $DIST_PATH/testsuite/check-blistest.sh ./output.testsuite
fi

export BLIS_THREAD_IMPL="single"
ctest -R blis-test-.blat. -V | tee output.testsuite
$DIST_PATH/blastest/check-blastest.sh

pwd
ls -lh output.testsuite*

