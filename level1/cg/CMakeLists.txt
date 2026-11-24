cmake_minimum_required(VERSION 3.24)
project(hpcperf_cg LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

# npbparams.hpp is pre-generated with upstream sys/setparams for CLASS=B
# (see README to change the problem class).

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    add_executable(cg_cuda cuda/cg.cu common/c_print_results.cpp
                   common/c_randdp.cpp common/c_timers.cu common/wtime.cpp)

# Upstream ships a per-kernel timing table guarded by #if defined(PROFILING).
# OFF by default so the default output -- and therefore ctest -- is unchanged;
# tools/timing uses it to cross-check the nsys per-kernel numbers by name.
option(HPCPERF_NPB_PROFILING "Enable the upstream NPB per-kernel timing table" OFF)
if(HPCPERF_NPB_PROFILING)
    target_compile_definitions(cg_cuda PRIVATE PROFILING)
endif()
    target_include_directories(cg_cuda PRIVATE cuda common)
    set(_hpcperf_target cg_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(cg_hip hip/cg.cpp)
    target_include_directories(cg_hip PRIVATE hip)
    set_source_files_properties(hip/cg.cpp PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target cg_hip)
else()
    message(FATAL_ERROR "Unknown BACKEND '${BACKEND}'; expected CUDA or HIP")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)

if(BUILD_TESTING)
    add_test(NAME cg_run COMMAND ${_hpcperf_target})
    set_tests_properties(cg_run PROPERTIES TIMEOUT 1200
        PASS_REGULAR_EXPRESSION "Verification    =               SUCCESSFUL"
        FAIL_REGULAR_EXPRESSION "UNSUCCESSFUL;NOT PERFORMED")
endif()
