#!/bin/bash

set -eo pipefail

# Builds ci/cmake-consumer, a parent project that uses BLIS through
# add_subdirectory, FetchContent and find_package, and checks what BLIS brings
# into the parent: no foreign target names, no tests, no install rules unless
# asked, the library kind BUILD_SHARED_LIBS selects (also on a reconfigure), the
# parent's output dirs, versioned find_package(blis) and the plugin helpers. The
# opt-in parts are checked too: the BLIS tests, BLIS_INSTALL and distclean.
#
# Usage: do_cmake_consumer.sh [workdir]   (default: ./_consumer)
# The workdir is wiped first, so it must be missing, empty, or made by an
# earlier run (it holds the marker file .do_cmake_consumer).
# Environment: BLIS_CONFIG (default generic), CMAKE_GENERATOR (default Ninja
# when ninja is on PATH), JOBS (default 4).

DIST_PATH=$(cd "$(dirname "$0")/.." && pwd)
CONSUMER=$DIST_PATH/ci/cmake-consumer
WORK=${1:-$PWD/_consumer}
CONFIG=${BLIS_CONFIG:-generic}
JOBS=${JOBS:-4}
if [ -z "$CMAKE_GENERATOR" ] && command -v ninja > /dev/null; then
    export CMAKE_GENERATOR=Ninja
fi

fail() {
    echo "do_cmake_consumer: FAIL: $*" >&2
    exit 1
}

# Wipe only a dir this script made: never a user's dir passed by mistake.
MARKER=.do_cmake_consumer
if [ -e "$WORK" ]; then
    [ -d "$WORK" ] || fail "$WORK exists and is not a directory"
    if [ -n "$(ls -A "$WORK")" ] && [ ! -e "$WORK/$MARKER" ]; then
        fail "$WORK is not empty and was not made by this script (no $MARKER); not wiping it"
    fi
fi
rm -rf "$WORK"
mkdir -p "$WORK"
touch "$WORK/$MARKER"
WORK=$(cd "$WORK" && pwd)

step() {
    echo
    echo "=== $* ==="
}

# configure <name> [cmake args...]: configure the consumer in $WORK/<name>.
configure() {
    local name=$1
    shift
    cmake -S "$CONSUMER" -B "$WORK/$name" -DBLIS_CONFIG="$CONFIG" \
        -DBLIS_CONSUMER_SOURCE="$DIST_PATH" -DCMAKE_INSTALL_PREFIX="$WORK/$name-prefix" "$@"
}

build_and_run() {
    local name=$1
    cmake --build "$WORK/$name" -j "$JOBS"
    ctest --test-dir "$WORK/$name" --output-on-failure
}

# Exactly the parent's one test is registered.
expect_only_consumer_test() {
    local n
    n=$(ctest --test-dir "$WORK/$1" -N | sed -n 's/^Total Tests: //p')
    [ "$n" = 1 ] || fail "$1: expected only the consumer's test, ctest lists $n"
}

# expect_libs <name> <static yes|no> <shared yes|no> [dir]: which libblis
# files the build dir holds, wherever they are; with [dir], they are all there.
expect_libs() {
    local found has_static=no has_shared=no f
    found=$(find "$WORK/$1" \( -type f -o -type l \) \( -name 'libblis.a' -o -name 'libblis*.so*' -o -name 'libblis*.dylib' \) | sort)
    grep -q '/libblis\.a$' <<< "$found" && has_static=yes
    grep -q -e '\.so' -e '\.dylib$' <<< "$found" && has_shared=yes
    [ "$has_static/$has_shared" = "$2/$3" ] \
        || fail "$1: static=$has_static shared=$has_shared, want static=$2 shared=$3; found:"$'\n'"$found"
    if [ -n "$4" ]; then
        while IFS= read -r f; do
            [ "$(dirname "$f")" = "$4" ] || fail "$1: $f is not in $4"
        done <<< "$found"
    fi
}

# No test program from BLIS was built as part of the parent's 'all'.
expect_no_blis_test_binaries() {
    if [ -n "$(find "$WORK/$1" -type f \( -name 'test_libblis.x*' -o -name '?blat?.x*' \) -print -quit)" ]; then
        fail "$1: BLIS test programs were built"
    fi
}

# The parent's install holds only its own program.
expect_install_only_consumer() {
    local prefix=$WORK/$1-prefix files
    rm -rf "$prefix"
    cmake --install "$WORK/$1"
    [ -d "$prefix" ] || fail "$1: install made no $prefix"
    files=$(cd "$prefix" && find . \( -type f -o -type l \) | sort)
    [ "$files" = "./bin/consumer" ] || fail "$1: install has more than bin/consumer:"$'\n'"$files"
}

step "subdirectory: static by default"
configure sub-static -DBLIS_CONSUMER_MODE=subdirectory "-DBLIS_CONSUMER_EXPECT=blis_static;-"
build_and_run sub-static
expect_only_consumer_test sub-static
expect_libs sub-static yes no
expect_no_blis_test_binaries sub-static
expect_install_only_consumer sub-static

step "subdirectory: reconfigure with BUILD_SHARED_LIBS=ON switches to the shared library"
# The static archive of the first build stays behind; the build must not remake it.
find "$WORK/sub-static" -name libblis.a -delete
cmake "$WORK/sub-static" -DBUILD_SHARED_LIBS=ON "-DBLIS_CONSUMER_EXPECT=blis_shared;-"
build_and_run sub-static
expect_libs sub-static no yes

step "subdirectory: BUILD_SHARED_LIBS selects the shared library, CBLAS headers"
configure sub-shared -DBLIS_CONSUMER_MODE=subdirectory -DBUILD_SHARED_LIBS=ON \
    -DBLIS_ENABLE_CBLAS=ON -DBLIS_CONSUMER_CBLAS=ON "-DBLIS_CONSUMER_EXPECT=blis_shared;-"
build_and_run sub-shared
expect_only_consumer_test sub-shared
expect_libs sub-shared no yes
expect_no_blis_test_binaries sub-shared
expect_install_only_consumer sub-shared

step "subdirectory: BLIS_INSTALL=ON installs BLIS beside the parent"
cmake "$WORK/sub-shared" -DBLIS_INSTALL=ON
cmake --build "$WORK/sub-shared" -j "$JOBS"
rm -rf "$WORK/sub-shared-prefix"
cmake --install "$WORK/sub-shared"
for f in include/blis/blis.h include/blis/cblas.h include/blis.h lib/cmake/blis/blisConfig.cmake share/pkgconfig/blis.pc; do
    [ -e "$WORK/sub-shared-prefix/$f" ] || fail "sub-shared: BLIS_INSTALL=ON did not install $f"
done
"$WORK/sub-shared-prefix/bin/consumer"

step "subdirectory: both libraries, blis::blis-static, the parent's output dirs, examples"
configure sub-both -DBLIS_CONSUMER_MODE=subdirectory -DBLIS_ENABLE_STATIC=ON -DBLIS_ENABLE_SHARED=ON \
    "-DBLIS_CONSUMER_EXPECT=blis_shared;blis_static" -DBLIS_CONSUMER_STATIC_EXE=ON -DBLIS_CONSUMER_OUTPUT_DIRS=ON \
    -DBLIS_BUILD_EXAMPLES=ON
build_and_run sub-both
expect_libs sub-both yes yes "$WORK/sub-both/lib"
[ -x "$WORK/sub-both/bin/consumer" ] || fail "sub-both: no consumer in the parent's bin dir"
# The examples follow the parent's runtime dir, where a shared BLIS also goes.
compgen -G "$WORK/sub-both/bin/example-oapi-*" > /dev/null || fail "sub-both: no examples in the parent's bin dir"
[ -z "$(find "$WORK/sub-both/blis" -type f -name 'example-*' -print -quit)" ] \
    || fail "sub-both: examples built outside the parent's bin dir"

step "subdirectory: BLIS_BUILD_TESTING=ON runs the BLIS tests, BLIS_MAKE_TARGETS=ON, distclean"
configure sub-tests -DBLIS_CONSUMER_MODE=subdirectory -DBLIS_BUILD_TESTING=ON -DBLIS_MAKE_TARGETS=ON \
    -DBLIS_CONSUMER_ALLOW_FOREIGN_TARGETS=ON
# Capture first: with pipefail, grep -q closing the pipe early can fail ctest.
tests=$(ctest --test-dir "$WORK/sub-tests" -N)
grep -q 'blis-test-fast' <<< "$tests" || fail "sub-tests: BLIS tests not registered"
cmake --build "$WORK/sub-tests" -j "$JOBS"
ctest --test-dir "$WORK/sub-tests" -L '^fast$' --no-tests=error --output-on-failure
ctest --test-dir "$WORK/sub-tests" -R '^consumer$' --no-tests=error --output-on-failure
# distclean removes the libraries and generated files and marks the parent's
# cache for a reconfigure; the next build makes everything again.
cmake --build "$WORK/sub-tests" --target distclean
cmake --build "$WORK/sub-tests" -j "$JOBS"
expect_libs sub-tests yes no
ctest --test-dir "$WORK/sub-tests" -R '^consumer$' --no-tests=error --output-on-failure

step "fetchcontent: find_package(blis) through the redirect dir, BLIS_CONFIG=auto from the parent"
configure fetch -DBLIS_CONSUMER_MODE=fetchcontent -DBLIS_CONSUMER_PARENT_CONFIG=auto
# A second configure must give the same package (version file, plugin helpers).
cmake "$WORK/fetch"
build_and_run fetch
expect_only_consumer_test fetch
expect_libs fetch yes no
expect_install_only_consumer fetch

step "package: find_package(blis) against an install"
cmake -S "$DIST_PATH" -B "$WORK/blis-standalone" -DBLIS_CONFIG="$CONFIG" \
    -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$WORK/blis-prefix"
cmake --build "$WORK/blis-standalone" -j "$JOBS"
cmake --install "$WORK/blis-standalone"
configure package -DBLIS_CONSUMER_MODE=package -DCMAKE_PREFIX_PATH="$WORK/blis-prefix"
build_and_run package

echo
echo "do_cmake_consumer: all checks passed"
