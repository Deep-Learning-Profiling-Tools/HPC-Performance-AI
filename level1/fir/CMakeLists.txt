cmake_minimum_required(VERSION 3.24)
project(hpcperf_fir LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

# the frozen driver: <backend>/main.cc + common/fir_benchmark.cc (upstream's FirBenchmark: the input, the CPU
# reference Verify, the golden capture); the implementation: <backend>/impl/default.* (interface <backend>/impl/impl.h)
set(COMMON_SRCS
    common/fir_benchmark.cc)

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    add_executable(fir_cuda cuda/main.cc cuda/impl/default.cu ${COMMON_SRCS})
    target_include_directories(fir_cuda PRIVATE common cuda ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    set(_hpcperf_target fir_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(fir_hip hip/main.cc hip/impl/default.hip ${COMMON_SRCS})
    target_include_directories(fir_hip PRIVATE common hip)
    # tools/timing ROI: hip/main.cc carries the ROI markers (and hipFree(0)); it is compiled as HIP like the
    # implementation, so that hpcperf_roi.h selects ROCTX (__HIP_PLATFORM_AMD__ is defined for HIP sources only); as
    # CXX it would annotate with NVTX, invisible to rocprof (UNTESTED: no ROCm)
    set_source_files_properties(hip/main.cc hip/impl/default.hip PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target fir_hip)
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
    add_test(NAME fir_run COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} --exe $<TARGET_FILE:${_hpcperf_target}> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest)
    set_tests_properties(fir_run PROPERTIES TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
endif()
