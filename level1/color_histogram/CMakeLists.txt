cmake_minimum_required(VERSION 3.24)
project(hpcperf_color_histogram LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

set(COMMON_SRCS
    common/hist_benchmark.cc
    common/benchmark_runner.cc
    common/time_measurement_impl.cc
    common/time_keeper_impl.cc
    common/time_keeper_summary_printer.cc
    common/timer_impl.cc)

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    add_executable(color_histogram_cuda cuda/main.cc cuda/hist_cuda_benchmark.cu ${COMMON_SRCS})
    target_include_directories(color_histogram_cuda PRIVATE common cuda ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    set(_hpcperf_target color_histogram_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(color_histogram_hip hip/main.cc hip/hist_hip_benchmark.hip ${COMMON_SRCS})
    target_include_directories(color_histogram_hip PRIVATE common hip)
    set_source_files_properties(hip/hist_hip_benchmark.hip PROPERTIES LANGUAGE HIP)
    # tools/timing ROI: the files with the ROI markers are compiled as HIP like the backend's own source, so that
    # hpcperf_roi.h selects ROCTX (__HIP_PLATFORM_AMD__ is defined for HIP sources only); as CXX they would annotate
    # with NVTX, invisible to rocprof (UNTESTED: no ROCm)
    set_source_files_properties(common/hist_benchmark.cc common/benchmark_runner.cc PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target color_histogram_hip)
else()
    message(FATAL_ERROR "Unknown BACKEND '${BACKEND}'; expected CUDA or HIP")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)
# tools/golden: CPU-reference gate (off by default) and output capture (tools/golden/README.md)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/golden)

if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # one plain run of the registry's default input (no CPU reference, the fixed default seed), its
    # output compared with the frozen B200 golden reference (reference/<input>.json)
    add_test(NAME color_histogram_run COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} --exe $<TARGET_FILE:${_hpcperf_target}> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest)
    set_tests_properties(color_histogram_run PROPERTIES TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
endif()
