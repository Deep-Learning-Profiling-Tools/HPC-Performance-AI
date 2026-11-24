cmake_minimum_required(VERSION 3.24)
project(hpcperf_mg LANGUAGES CXX)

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
    # the frozen driver (cuda/main.cu, with NPB's common files) + the implementation (cuda/impl/default.cu;
    # interface cuda/impl/impl.h). Upstream's per-kernel PROFILING timing table went with NPB's timers (the measured
    # time is the ROI), so this benchmark has no HPCPERF_NPB_PROFILING option any more.
    add_executable(mg_cuda cuda/main.cu cuda/impl/default.cu common/c_print_results.cpp
                   common/c_randdp.cpp common/c_timers.cu common/wtime.cpp)
    target_include_directories(mg_cuda PRIVATE cuda common)
    set(_hpcperf_target mg_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(mg_hip hip/main.cpp hip/impl/default.cpp)
    target_include_directories(mg_hip PRIVATE hip)
    set_source_files_properties(hip/main.cpp hip/impl/default.cpp PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target mg_hip)
else()
    message(FATAL_ERROR "Unknown BACKEND '${BACKEND}'; expected CUDA or HIP")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)

if(BUILD_TESTING)
    add_test(NAME mg_run COMMAND ${_hpcperf_target})
    set_tests_properties(mg_run PROPERTIES TIMEOUT 1200
        PASS_REGULAR_EXPRESSION "Verification    =               SUCCESSFUL"
        FAIL_REGULAR_EXPRESSION "UNSUCCESSFUL;NOT PERFORMED")
endif()
