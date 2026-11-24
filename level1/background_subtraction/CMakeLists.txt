cmake_minimum_required(VERSION 3.24)
project(hpcperf_background_subtraction LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    # the frozen driver (cuda/main.cu) + the implementation (cuda/impl/default.cu; interface cuda/impl/impl.h)
    add_executable(background_subtraction_cuda cuda/main.cu cuda/impl/default.cu)
    target_include_directories(background_subtraction_cuda PRIVATE common)
    set(_hpcperf_target background_subtraction_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(background_subtraction_hip hip/main.cu hip/impl/default.cu)
    set_source_files_properties(hip/main.cu hip/impl/default.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(background_subtraction_hip PRIVATE common)
    set(_hpcperf_target background_subtraction_hip)
else()
    message(FATAL_ERROR "Unknown BACKEND '${BACKEND}'; expected CUDA or HIP")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)
# tools/golden: CPU-reference gate (off by default) and output capture (tools/golden/README.md)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/golden)

if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # one plain run of the registry's default input (no CPU reference), its output compared with
    # the frozen B200 golden reference (reference/<input>.json)
    add_test(NAME background_subtraction_run COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} --exe $<TARGET_FILE:${_hpcperf_target}> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest)
    set_tests_properties(background_subtraction_run PROPERTIES TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
endif()
