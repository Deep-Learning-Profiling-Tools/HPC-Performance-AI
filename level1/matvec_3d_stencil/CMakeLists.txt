cmake_minimum_required(VERSION 3.24)
project(hpcperf_matvec_3d_stencil LANGUAGES CXX)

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
    add_executable(matvec_3d_stencil_cuda cuda/main.cu cuda/impl/default.cu)
    target_include_directories(matvec_3d_stencil_cuda PRIVATE common)
    set(_hpcperf_target matvec_3d_stencil_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(matvec_3d_stencil_hip hip/main.cpp hip/impl/default.cpp)
    target_include_directories(matvec_3d_stencil_hip PRIVATE common)
    set_source_files_properties(hip/main.cpp hip/impl/default.cpp PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target matvec_3d_stencil_hip)
else()
    message(FATAL_ERROR "Unknown BACKEND '${BACKEND}'; expected CUDA or HIP")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)
# tools/golden: CPU-reference gate (off by default) and output capture (tools/golden/hpcperf_golden.h)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/golden)

if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # one plain run of the registry's default input (no CPU reference), its outputs compared with
    # the frozen B200 golden reference (reference/<input>.json)
    add_test(NAME matvec_3d_stencil_run COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} --exe $<TARGET_FILE:${_hpcperf_target}> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest)
    set_tests_properties(matvec_3d_stencil_run PROPERTIES TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
endif()
