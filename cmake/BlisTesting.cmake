# Semantics mirror testsuite/check-blistest.sh and blastest/check-blastest.sh.

# Each test runs its executable through cmake/BlisRunTest.cmake or
# cmake/BlisRunBlastest.cmake, which prefix it with one launcher. At configure
# time that is CMAKE_CROSSCOMPILING_EMULATOR (passed as -DLAUNCHER). At test
# time a non-empty TESTSUITE_WRAPPER environment variable (same meaning as
# make's TESTSUITE_WRAPPER, e.g. `qemu-aarch64 -L /usr/aarch64-linux-gnu`)
# replaces it, so a command never gets two prefixes.
if(CMAKE_CROSSCOMPILING AND CMAKE_CROSSCOMPILING_EMULATOR)
    list(JOIN CMAKE_CROSSCOMPILING_EMULATOR " " _blis_launcher)
else()
    set(_blis_launcher "")
endif()

# On Windows a test program linked to the shared library finds the DLL only
# through PATH: put the library's dir first (a parent project may move it with
# CMAKE_RUNTIME_OUTPUT_DIRECTORY). The rest of PATH is ctest's own.
function(_blis_test_dll_path test)
    if(WIN32)
        set_tests_properties(
            ${test}
            PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${BLIS_LINK_TARGET}>"
        )
    endif()
endfunction()

function(blis_register_testsuite_tests)
    set(_variants
        "full:testsuite/input.general:testsuite/input.operations"
        "fast:testsuite/input.general.fast:testsuite/input.operations.fast"
        "mixed:testsuite/input.general.mixed:testsuite/input.operations.mixed"
        "salt:testsuite/input.general.salt:testsuite/input.operations.salt"
    )
    foreach(v ${_variants})
        string(REPLACE ":" ";" parts "${v}")
        list(GET parts 0 name)
        list(GET parts 1 gen)
        list(GET parts 2 ops)
        set(_exe "$<TARGET_FILE:test_libblis.x>")
        add_test(
            NAME blis-test-${name}
            COMMAND
                ${CMAKE_COMMAND} "-DEXE=${_exe}" "-DLAUNCHER=${_blis_launcher}" -Darg1=-g
                -Darg2=${BLIS_SOURCE_DIR}/${gen} -Darg3=-o -Darg4=${BLIS_SOURCE_DIR}/${ops}
                -DWORK_DIR=${PROJECT_BINARY_DIR} -P ${BLIS_SOURCE_DIR}/cmake/BlisRunTest.cmake
        )
        set_tests_properties(blis-test-${name} PROPERTIES LABELS "${name}")
        _blis_test_dll_path(blis-test-${name})
    endforeach()
endfunction()

function(blis_register_blastest_tests)
    # The error-exit tests need the driver's xerbla_ to replace the library's.
    # Calls inside a Windows DLL always reach the DLL's own xerbla_, so drivers
    # linked to it skip those tests.
    set(_no_error_exits "")
    if(WIN32 AND BLIS_LINK_TARGET STREQUAL "blis_shared")
        set(_no_error_exits "-DNO_ERROR_EXITS=ON")
    endif()
    foreach(p s d c z)
        foreach(l 1 2 3)
            set(drv "${p}blat${l}")
            set(_scratch "${PROJECT_BINARY_DIR}/blastest_run/${drv}")
            file(MAKE_DIRECTORY "${_scratch}")
            set(_exe "$<TARGET_FILE:${drv}.x>")
            add_test(
                NAME blastest-${drv}
                COMMAND
                    ${CMAKE_COMMAND} "-DEXE=${_exe}" "-DLAUNCHER=${_blis_launcher}"
                    -DINPUT=${BLIS_SOURCE_DIR}/blastest/input/${drv}.in -DLEVEL=${l} -DSCRATCH=${_scratch}
                    ${_no_error_exits} -P ${BLIS_SOURCE_DIR}/cmake/BlisRunBlastest.cmake
            )
            set_tests_properties(blastest-${drv} PROPERTIES LABELS "blastest")
            _blis_test_dll_path(blastest-${drv})
        endforeach()
    endforeach()
endfunction()
