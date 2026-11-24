cmake_minimum_required(VERSION 3.24)
project(hpcperf_black_scholes LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

set(COMMON_SRCS
    common/bs_benchmark.cc
    common/benchmark_runner.cc
    common/time_measurement_impl.cc
    common/time_keeper_impl.cc
    common/time_keeper_summary_printer.cc
    common/timer_impl.cc)

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    add_executable(black_scholes_cuda cuda/main.cc cuda/bs_cuda_benchmark.cu ${COMMON_SRCS})
    target_include_directories(black_scholes_cuda PRIVATE common cuda ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    set(_hpcperf_target black_scholes_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(black_scholes_hip hip/main.cc hip/bs_hip_benchmark.cpp ${COMMON_SRCS})
    target_include_directories(black_scholes_hip PRIVATE common hip)
    set_source_files_properties(hip/bs_hip_benchmark.cpp PROPERTIES LANGUAGE HIP)
    # [HPC-Performance-AI fix] hip/main.cc includes bs_hip_benchmark.h -> <hip/hip_runtime.h>, which a plain C++
    # compilation rejects (no HIP platform defined): it is a HIP source
    set_source_files_properties(hip/main.cc PROPERTIES LANGUAGE HIP)
    # tools/timing ROI: the files with the ROI markers are compiled as HIP like the backend's own source, so that
    # hpcperf_roi.h selects ROCTX (__HIP_PLATFORM_AMD__ is defined for HIP sources only); as CXX they would annotate
    # with NVTX, invisible to rocprof (UNTESTED: no ROCm)
    set_source_files_properties(common/bs_benchmark.cc common/benchmark_runner.cc PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target black_scholes_hip)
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
    add_test(NAME black_scholes_run COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} --exe $<TARGET_FILE:${_hpcperf_target}> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest)
    set_tests_properties(black_scholes_run PROPERTIES TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
endif()
