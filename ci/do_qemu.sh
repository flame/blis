#!/bin/bash

set -eo pipefail
set -x

# This script runs the BLIS testsuite under various QEMU emulators for cross-compiled targets.
# It is designed to run AFTER the build is complete (cmake --build).
# Configuration, building, and installation should be handled by CI configuration (config.yml).
#
# Usage: ci/do_qemu.sh [config]
# If config is "arm64" or "arm32", the script tests all sub-configurations.
# Otherwise, it tests the specified configuration.

# Determine the config to test
CONFIG="${1:-generic}"

if [ -z "$BLIS_CONFIG" ]; then
    BLIS_CONFIG="$CONFIG"
fi

# Set up QEMU binary, toolchain path, and sub-configurations based on architecture
case "$BLIS_CONFIG" in
    rv32iv|rv64iv|sifive_x280)
        echo "RISC-V tests run via ci/do_testsuite.sh with TESTSUITE_WRAPPER (job parameter qemu_cpu in .circleci/config.yml)." >&2
        exit 1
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
        TESTSUITE_WRAPPER="$QEMU $QEMU_FLAGS"
    else
        TESTSUITE_WRAPPER=""
    fi

    export BLIS_CONFIG="$subconfig"
    export BLIS_ARCH_TYPE="$subconfig"
    export TESTSUITE_WRAPPER="$TESTSUITE_WRAPPER"

    # Run tests with ctest
    ctest -R blis-test-fast -V | tee output.testsuite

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
done

echo ""
echo "========================================"
echo "All QEMU tests completed successfully!"
echo "========================================"
