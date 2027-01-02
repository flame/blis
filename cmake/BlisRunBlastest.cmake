# Runs one blastest driver in SCRATCH and mirrors blastest/check-blastest.sh.

# Always start from a clean scratch: a stale out.* from a previously crashed
# run must not false-fail this one.
file(REMOVE_RECURSE "${SCRATCH}")
file(MAKE_DIRECTORY "${SCRATCH}")
set(out "${SCRATCH}/out.driver")

# NO_ERROR_EXITS: levels 2/3 read a copy of INPUT that turns the error-exit
# tests off. They need the driver's xerbla_ to replace the library's, which a
# Windows DLL does not allow: its own calls always reach its own xerbla_.
if(NO_ERROR_EXITS AND NOT LEVEL STREQUAL "1")
    file(READ "${INPUT}" _in)
    string(REGEX REPLACE "(^|\n)T( +LOGICAL FLAG, T TO TEST ERROR EXITS\\.)" "\\1F\\2" _in_copy "${_in}")
    if(_in_copy STREQUAL _in)
        message(FATAL_ERROR "no line 'T ... T TO TEST ERROR EXITS.' in ${INPUT}")
    endif()
    get_filename_component(_in_name "${INPUT}" NAME)
    set(INPUT "${SCRATCH}/${_in_name}")
    file(WRITE "${INPUT}" "${_in_copy}")
endif()

# Prefix the driver with one launcher, as cmake/BlisRunTest.cmake does: a
# non-empty TESTSUITE_WRAPPER in the environment (e.g. from do_sde.sh) replaces
# LAUNCHER (the cross-compiling emulator). The driver runs in SCRATCH, so the
# wrapper must not use paths relative to the caller's directory.
set(_cmd "${EXE}")
if(NOT "$ENV{TESTSUITE_WRAPPER}" STREQUAL "")
    set(LAUNCHER "$ENV{TESTSUITE_WRAPPER}")
endif()
if(NOT "${LAUNCHER}" STREQUAL "")
    separate_arguments(_launch_list NATIVE_COMMAND "${LAUNCHER}")
    list(LENGTH _launch_list _launch_len)
    if(_launch_len GREATER 0)
        list(INSERT _cmd 0 ${_launch_list})
    endif()
endif()

# Level 1 reads no input; levels 2/3 read the .in file from stdin. All levels
# run in SCRATCH so their summary and snapshot files land there.
set(_input_args)
if(NOT LEVEL STREQUAL "1")
    set(_input_args INPUT_FILE "${INPUT}")
endif()
execute_process(
    COMMAND ${_cmd}
    RESULT_VARIABLE rv
    ${_input_args}
    OUTPUT_FILE "${out}"
    ERROR_VARIABLE err
    WORKING_DIRECTORY "${SCRATCH}"
)
if(NOT rv EQUAL 0)
    message(FATAL_ERROR "${EXE} exited with status ${rv}\n${err}")
endif()

# Drivers write their summaries into files named by the first record of the
# .in file (out.<drvname> in SCRATCH); level-1 goes to stdout (out.driver).
# Levels 2/3 must have produced their summary file: if it is missing, the
# driver did not run its tests and there is nothing to check.
if(NOT LEVEL STREQUAL "1")
    file(STRINGS "${INPUT}" _first LIMIT_COUNT 1)
    if(NOT _first MATCHES "^'([^']+)'")
        message(FATAL_ERROR "cannot read the summary file name from ${INPUT}")
    endif()
    set(_summary "${SCRATCH}/${CMAKE_MATCH_1}")
    if(NOT EXISTS "${_summary}")
        message(FATAL_ERROR "${EXE} wrote no summary file ${_summary}\n${err}")
    endif()
endif()

# Levels 2/3 flag failures with "****" (what check-blastest.sh greps for); the
# level-1 drivers print a bare "FAIL" line instead, which "****" misses.
file(GLOB summaries "${SCRATCH}/out.*")
set(failed FALSE)
foreach(s ${summaries})
    file(STRINGS "${s}" bad REGEX "\\*\\*\\*\\*|^ +FAIL *$")
    if(bad)
        set(failed TRUE)
        message(STATUS "failures found in ${s}:\n${bad}")
    endif()
endforeach()
if(failed)
    message(FATAL_ERROR "BLAS test driver reported failures (see ${SCRATCH}/out.*)")
endif()
