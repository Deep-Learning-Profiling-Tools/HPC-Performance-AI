cmake_minimum_required(VERSION 3.24)
project(hpcperf_pagerank LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

set(COMMON_SRCS
    common/pr_benchmark.cc
    common/benchmark_runner.cc
    common/time_measurement_impl.cc
    common/time_keeper_impl.cc
    common/time_keeper_summary_printer.cc
    common/timer_impl.cc)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
# Deterministic input generation (upstream data server is offline; the CSR
# matrix is a seeded random link matrix; GPU PageRank is verified against the
# upstream CPU reference).
execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data/gen_input.py
                        ${CMAKE_CURRENT_BINARY_DIR}/data RESULT_VARIABLE _gen_rc)
if(NOT _gen_rc EQUAL 0)
    message(FATAL_ERROR "input generation failed")
endif()

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    add_executable(pagerank_cuda cuda/main.cc cuda/pr_cuda_benchmark.cu ${COMMON_SRCS})
    target_include_directories(pagerank_cuda PRIVATE common cuda ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    set(_hpcperf_target pagerank_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(pagerank_hip hip/main.cc hip/pr_hip_benchmark.hip ${COMMON_SRCS})
    target_include_directories(pagerank_hip PRIVATE common hip)
    set_source_files_properties(hip/pr_hip_benchmark.hip PROPERTIES LANGUAGE HIP)
    # tools/timing ROI: the files with the ROI markers are compiled as HIP like the backend's own source, so that
    # hpcperf_roi.h selects ROCTX (__HIP_PLATFORM_AMD__ is defined for HIP sources only); as CXX they would annotate
    # with NVTX, invisible to rocprof (UNTESTED: no ROCm)
    set_source_files_properties(common/pr_benchmark.cc common/benchmark_runner.cc PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target pagerank_hip)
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
    add_test(NAME pagerank_run COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} --exe $<TARGET_FILE:${_hpcperf_target}> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest)
    set_tests_properties(pagerank_run PROPERTIES TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
    # correctness probe (inputs.yaml purpose: correctness-probe): the default matrix with -m 5, on which the
    # iteration count and late partial work are visible; checked against its own frozen reference, never timed
    add_test(NAME pagerank_probe COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} nodes16384-m5 --exe $<TARGET_FILE:${_hpcperf_target}> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest-probe)
    set_tests_properties(pagerank_probe PROPERTIES TIMEOUT 300
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
endif()
