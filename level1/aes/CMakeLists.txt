cmake_minimum_required(VERSION 3.24)
project(hpcperf_aes LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

# the frozen driver: <backend>/main.cc + common/aes_benchmark.cc (upstream's AesBenchmark: the input, the CPU
# reference Verify, the golden capture); the implementation: <backend>/impl/default.* (interface <backend>/impl/impl.h)
set(COMMON_SRCS
    common/aes_benchmark.cc)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
# Deterministic input generation (upstream data server is offline; input
# content does not affect correctness semantics -- GPU output is verified
# against the upstream CPU AES reference).
execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/data/gen_input.py
                        ${CMAKE_CURRENT_BINARY_DIR}/data RESULT_VARIABLE _gen_rc)
if(NOT _gen_rc EQUAL 0)
    message(FATAL_ERROR "input generation failed")
endif()

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    add_executable(aes_cuda cuda/main.cc cuda/impl/default.cu ${COMMON_SRCS})
    target_include_directories(aes_cuda PRIVATE common cuda ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    set(_hpcperf_target aes_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(aes_hip hip/main.cc hip/impl/default.hip ${COMMON_SRCS})
    target_include_directories(aes_hip PRIVATE common hip)
    # tools/timing ROI: hip/main.cc carries the ROI markers (and hipFree(0)); it is compiled as HIP like the
    # implementation, so that hpcperf_roi.h selects ROCTX (__HIP_PLATFORM_AMD__ is defined for HIP sources only); as
    # CXX it would annotate with NVTX, invisible to rocprof (UNTESTED: no ROCm)
    set_source_files_properties(hip/main.cc hip/impl/default.hip PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target aes_hip)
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
    add_test(NAME aes_run COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} --exe $<TARGET_FILE:${_hpcperf_target}> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest)
    set_tests_properties(aes_run PROPERTIES TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
endif()
