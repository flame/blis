#!/bin/bash

set -eo pipefail
set -x

# This script runs the fast BLIS testsuite and the BLAS test drivers under
# QEMU user mode for cross-compiled targets, once per sub-configuration.
# Run it from the CMake build directory, after the build (cmake --build).
# Configuration, building, and installation are handled by .circleci/config.yml.
#
# Usage: ci/do_qemu.sh [config]
# If config is "arm64" or "arm32", the script tests all sub-configurations.
# Otherwise, it tests the specified configuration.
#
# Every ctest call uses --no-tests=error so that a test name or label that
# matches nothing fails instead of passing vacuously.

# Determine the config to test
CONFIG="${1:-generic}"

if [ -z "$BLIS_CONFIG" ]; then
    BLIS_CONFIG="$CONFIG"
fi

# Source tree root, derived from this script's location (as in do_sde.sh).
# The wrapper needs absolute paths: the BLAS test drivers run in their own
# scratch directories.
DIST_PATH=$(cd "$(dirname "$0")/.." && pwd)

# Extra QEMU arguments appended after -cpu and -L.
QEMU_EXTRA=""

# Set up QEMU binary, toolchain path, and sub-configurations based on architecture.
#
# RISC-V: ci/do_riscv.sh unpacks the toolchain and a QEMU build into
# $DIST_PATH/../toolchain. vext_spec=v1.0,v=true enables the ratified vector
# extension, which QEMU leaves off by default. -B 0x100000 (guest base
# address) is carried over from master's make CI.
case "$BLIS_CONFIG" in
    rv64iv)
        QEMU="$(cd "$DIST_PATH/.." && pwd)/toolchain/qemu-riscv64"
        TOOLCHAIN=""
        QEMU_EXTRA="-B 0x100000"
        # VLEN=128, the smallest the V spec allows; the rviv kernels read VLEN at run time.
        SUBCONFIGS=(
            "rv64iv:rv64,vext_spec=v1.0,v=true,vlen=128"
        )
        IS_FAMILY=0
        ;;
    rv32iv)
        QEMU="$(cd "$DIST_PATH/.." && pwd)/toolchain/qemu-riscv32"
        TOOLCHAIN=""
        QEMU_EXTRA="-B 0x100000"
        # VLEN=128, the smallest the V spec allows; the rviv kernels read VLEN at run time.
        SUBCONFIGS=(
            "rv32iv:rv32,vext_spec=v1.0,v=true,vlen=128"
        )
        IS_FAMILY=0
        ;;
    sifive_x280)
        QEMU="$(cd "$DIST_PATH/.." && pwd)/toolchain/qemu-riscv64"
        TOOLCHAIN=""
        QEMU_EXTRA="-B 0x100000"
        # VLEN=512 is required: config/sifive_x280/make_defs.mk builds with
        # -march=..._zvl512b, which lets the compiler assume VLEN >= 512.
        SUBCONFIGS=(
            "sifive_x280:rv64,vext_spec=v1.0,v=true,vlen=512"
        )
        IS_FAMILY=0
        ;;
    sifive_rvv)
        QEMU="$(cd "$DIST_PATH/.." && pwd)/toolchain/qemu-riscv64"
        TOOLCHAIN=""
        QEMU_EXTRA="-B 0x100000"
        SUBCONFIGS=(
            "sifive_rvv:rv64,vext_spec=v1.0,v=true,vlen=128"
        )
        IS_FAMILY=0
        ;;
    arm64)
        QEMU="qemu-aarch64"
        TOOLCHAIN="/usr/aarch64-linux-gnu/"
        # ARM64 sub-configs: armsve, firestorm, thunderx2, cortexa57, cortexa53, generic
        # We focus on the primary variants that have specialized kernels
        SUBCONFIGS=(
            "firestorm:"
            "cortexa57:"
            "armsve:max,sve=true,sve512=true"
        )
        IS_FAMILY=1
        ;;
    arm32)
        QEMU="qemu-arm"
        TOOLCHAIN="/usr/arm-linux-gnueabihf/"
        SUBCONFIGS=(
            "cortexa15:cortex-a15"
            "cortexa9:cortex-a9"
        )
        IS_FAMILY=1
        ;;
    z15)
        QEMU="qemu-s390x"
        TOOLCHAIN="/usr/s390x-linux-gnu/"
        # Singleton: single test case with no sub-configs
        SUBCONFIGS=(
            "z15:max"
        )
        IS_FAMILY=0
        ;;
    *)
        # Generic/native configuration: no QEMU wrapper
        QEMU=""
        TOOLCHAIN=""
        SUBCONFIGS=(
            "$BLIS_CONFIG:"
        )
        IS_FAMILY=0
        ;;
esac

# Same threading environment as ci/do_testsuite.sh (and master's make CI).
export BLIS_JC_NT=1
export BLIS_IC_NT=2
export BLIS_JR_NT=1
export BLIS_IR_NT=1
export BLIS_THREAD_IMPL="single"

# Main test loop
for subconfig_spec in "${SUBCONFIGS[@]}"; do
    # Parse: subconfig:cpu_flags
    IFS=':' read -r subconfig cpu_flags <<< "$subconfig_spec"

    echo ""
    echo "========================================"
    if [ "$IS_FAMILY" -eq 1 ]; then
        echo "Testing $BLIS_CONFIG sub-configuration: $subconfig"
    else
        echo "Testing configuration: $subconfig"
    fi
    echo "========================================"

    # Build QEMU wrapper with CPU flags if specified
    if [ -n "$QEMU" ]; then
        QEMU_FLAGS=""
        if [ -n "$cpu_flags" ]; then
            QEMU_FLAGS="$QEMU_FLAGS -cpu $cpu_flags"
        fi
        if [ -n "$TOOLCHAIN" ]; then
            QEMU_FLAGS="$QEMU_FLAGS -L $TOOLCHAIN"
        fi
        if [ -n "$QEMU_EXTRA" ]; then
            QEMU_FLAGS="$QEMU_FLAGS $QEMU_EXTRA"
        fi
        TESTSUITE_WRAPPER="$QEMU $QEMU_FLAGS"
    else
        TESTSUITE_WRAPPER=""
    fi

    export BLIS_CONFIG="$subconfig"
    export BLIS_ARCH_TYPE="$subconfig"
    export TESTSUITE_WRAPPER="$TESTSUITE_WRAPPER"

    # Run the fast testsuite with ctest
    ctest --no-tests=error -R '^blis-test-fast$' -V | tee output.testsuite

    # Verify the correct configuration was used (for family configurations)
    if [ "$IS_FAMILY" -eq 1 ]; then
        TMP=$(grep "active sub-configuration" output.testsuite 2>/dev/null || true)
        if [ -n "$TMP" ]; then
            CONFIG_DETECTED=${TMP##* }
            if [ "$CONFIG_DETECTED" != "$subconfig" ]; then
                echo "Wrong sub-configuration detected:"
                echo "    Expected: $subconfig"
                echo "    Got: $CONFIG_DETECTED"
                exit 1
            fi
        fi
    fi

    mv output.testsuite output.testsuite.$subconfig

    # BLAS test drivers. Each ctest test (cmake/BlisRunBlastest.cmake) runs one
    # driver under TESTSUITE_WRAPPER and fails on its "****"/FAIL markers.
    ctest --no-tests=error -L '^blastest$' -V | tee output.testsuite.blastest-$subconfig
done

echo ""
echo "========================================"
echo "All QEMU tests completed successfully!"
echo "========================================"
