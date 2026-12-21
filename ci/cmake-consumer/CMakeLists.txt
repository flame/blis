# A parent project that uses BLIS from source, as add_subdirectory or
# FetchContent users do, or from an install through find_package. Driven by
# ci/do_cmake_consumer.sh, which checks what the parent builds and installs.
cmake_minimum_required(VERSION 3.25...4.4)
project(blis_consumer C)

# Target names parents commonly define; BLIS must leave them alone. With
# BLIS_MAKE_TARGETS=ON, BLIS defines some of them itself.
if(NOT BLIS_MAKE_TARGETS)
    add_custom_target(check)
    add_custom_target(uninstall)
    add_custom_target(libs)
    add_custom_target(headers)
endif()
include(CTest)

# The parent's output dirs; BLIS must put its libraries there too.
if(BLIS_CONSUMER_OUTPUT_DIRS)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()

set(BLIS_CONSUMER_MODE "subdirectory" CACHE STRING "How to get BLIS: subdirectory, fetchcontent or package")
set(BLIS_CONSUMER_SOURCE "" CACHE PATH "BLIS source tree (subdirectory and fetchcontent modes)")

# BLIS options set the way a parent sets them: a normal variable before adding BLIS.
if(DEFINED BLIS_CONSUMER_PARENT_CONFIG)
    set(BLIS_CONFIG "${BLIS_CONSUMER_PARENT_CONFIG}")
endif()

if(BLIS_CONSUMER_MODE STREQUAL "subdirectory")
    add_subdirectory("${BLIS_CONSUMER_SOURCE}" blis)
    set(_blis_dir "${BLIS_CONSUMER_SOURCE}")
elseif(BLIS_CONSUMER_MODE STREQUAL "fetchcontent")
    include(FetchContent)
    # OVERRIDE_FIND_PACKAGE: find_package(blis) below resolves to this source
    # build through the redirect dir, never to an installed BLIS.
    FetchContent_Declare(blis SOURCE_DIR "${BLIS_CONSUMER_SOURCE}" OVERRIDE_FIND_PACKAGE)
    FetchContent_MakeAvailable(blis)
    find_package(blis REQUIRED)
    if(NOT blis_CONFIG_NAME OR blis_CONFIG_NAME STREQUAL "auto" OR NOT blis_LIBRARIES STREQUAL "blis::blis")
        message(
            FATAL_ERROR
            "consumer: find_package(blis) through FetchContent: config '${blis_CONFIG_NAME}', libraries '${blis_LIBRARIES}'"
        )
    endif()
    message(STATUS "consumer: BLIS ${blis_VERSION}, configuration ${blis_CONFIG_NAME}")
    # The plugin helpers come with the package, as from an install.
    if(NOT COMMAND blis_plugin_frame_flags)
        message(FATAL_ERROR "consumer: find_package(blis) through FetchContent gave no blis_plugin_frame_flags")
    endif()
    set(_blis_dir "${blis_SOURCE_DIR}")
elseif(BLIS_CONSUMER_MODE STREQUAL "package")
    find_package(blis REQUIRED)
else()
    message(FATAL_ERROR "consumer: unknown BLIS_CONSUMER_MODE '${BLIS_CONSUMER_MODE}'")
endif()

if(_blis_dir)
    # Every target BLIS defines in the parent's build carries the blis_ prefix,
    # and BLIS registers no tests, unless the parent asks for them.
    set(_dirs "${_blis_dir}")
    set(_foreign "")
    set(_tests "")
    set(_examples "")
    while(_dirs)
        list(POP_FRONT _dirs _d)
        get_property(_t DIRECTORY "${_d}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(_n IN LISTS _t)
            if(_n MATCHES "^example-" AND BLIS_BUILD_EXAMPLES)
                list(APPEND _examples "${_n}")
            elseif(NOT _n MATCHES "^blis_")
                list(APPEND _foreign "${_n}")
            endif()
        endforeach()
        get_property(_ts DIRECTORY "${_d}" PROPERTY TESTS)
        list(APPEND _tests ${_ts})
        get_property(_s DIRECTORY "${_d}" PROPERTY SUBDIRECTORIES)
        list(APPEND _dirs ${_s})
    endwhile()
    if(_foreign AND NOT BLIS_CONSUMER_ALLOW_FOREIGN_TARGETS)
        message(FATAL_ERROR "consumer: BLIS defined targets without the blis_ prefix: ${_foreign}")
    endif()
    if(_tests AND NOT BLIS_BUILD_TESTING)
        message(FATAL_ERROR "consumer: BLIS registered tests: ${_tests}")
    endif()

    # Output dirs: the parent's CMAKE_<KIND>_OUTPUT_DIRECTORY where it sets one,
    # else BLIS's own (lib/, examples/<dir>/). ARCHIVE of the shared library is
    # where the Windows import library goes.
    set(_checks "blis_static:ARCHIVE" "blis_shared:LIBRARY" "blis_shared:RUNTIME" "blis_shared:ARCHIVE")
    foreach(_e IN LISTS _examples)
        list(APPEND _checks "${_e}:RUNTIME")
    endforeach()
    foreach(_c IN LISTS _checks)
        string(REPLACE ":" ";" _c "${_c}")
        list(GET _c 0 _tgt)
        list(GET _c 1 _kind)
        if(NOT TARGET ${_tgt})
            continue()
        endif()
        if(DEFINED CMAKE_${_kind}_OUTPUT_DIRECTORY)
            set(_want "${CMAKE_${_kind}_OUTPUT_DIRECTORY}")
        elseif(_tgt MATCHES "^example-([a-z]+)-")
            get_target_property(_bd blis_flat_headers BINARY_DIR)
            set(_want "${_bd}/examples/${CMAKE_MATCH_1}")
        else()
            get_target_property(_bd ${_tgt} BINARY_DIR)
            set(_want "${_bd}/lib")
        endif()
        get_target_property(_got ${_tgt} ${_kind}_OUTPUT_DIRECTORY)
        if(NOT _got STREQUAL _want)
            message(FATAL_ERROR "consumer: ${_tgt} ${_kind}_OUTPUT_DIRECTORY is '${_got}', want '${_want}'")
        endif()
    endforeach()
endif()

# BLIS_CONSUMER_EXPECT: the real targets blis::blis and blis::blis-static must
# alias ("-" for an alias that must not exist), e.g. "blis_shared;blis_static".
if(DEFINED BLIS_CONSUMER_EXPECT)
    set(_got "")
    foreach(_alias blis::blis blis::blis-static)
        if(TARGET ${_alias})
            get_target_property(_real ${_alias} ALIASED_TARGET)
            list(APPEND _got "${_real}")
        else()
            list(APPEND _got "-")
        endif()
    endforeach()
    if(NOT _got STREQUAL BLIS_CONSUMER_EXPECT)
        message(FATAL_ERROR "consumer: blis::blis;blis::blis-static alias '${_got}', want '${BLIS_CONSUMER_EXPECT}'")
    endif()
endif()

add_executable(consumer main.c)
target_link_libraries(consumer PRIVATE blis::blis)
if(BLIS_CONSUMER_CBLAS)
    target_compile_definitions(consumer PRIVATE BLIS_CONSUMER_CBLAS)
endif()
add_test(NAME consumer COMMAND consumer)

# The same program against the static library built next to the shared one.
if(BLIS_CONSUMER_STATIC_EXE)
    add_executable(consumer_static main.c)
    target_link_libraries(consumer_static PRIVATE blis::blis-static)
    add_test(NAME consumer_static COMMAND consumer_static)
endif()

# A plugin compiles its sources with the frame flags BLIS was built with.
if(COMMAND blis_plugin_frame_flags)
    add_library(consumer_plugin OBJECT main.c)
    # Linking blis::blis also orders the build after the generated blis.h.
    target_link_libraries(consumer_plugin PRIVATE blis::blis)
    blis_plugin_frame_flags(consumer_plugin)
endif()

if(NOT APPLE)
    set_target_properties(consumer PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
endif()
install(TARGETS consumer)

# find_package(blis) checks the version: the same major version is found,
# another is not. Last, since a failed find_package resets blis_FOUND and blis_DIR.
if(BLIS_CONSUMER_MODE MATCHES "^(fetchcontent|package)$")
    string(REGEX MATCH "^[0-9]+" _blis_major "${blis_VERSION}")
    if(_blis_major STREQUAL "")
        message(FATAL_ERROR "consumer: no major version in blis_VERSION '${blis_VERSION}'")
    endif()
    find_package(blis ${_blis_major} REQUIRED)
    find_package(blis 99 QUIET)
    if(blis_FOUND)
        message(FATAL_ERROR "consumer: find_package(blis 99) found BLIS ${blis_VERSION}")
    endif()
endif()
