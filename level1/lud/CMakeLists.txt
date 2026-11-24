cmake_minimum_required(VERSION 3.24)
project(hpcperf_lud LANGUAGES C CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default). Upstream Rodinia (HPC-FAIR/rodinia_3.1)
# provides no HIP implementation -> HIP is pending for this benchmark.
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA (HIP pending)")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA)

include(CTest)

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    # the frozen driver (cuda/lud.cu, common/common.c) + the implementation (cuda/impl/default.cu; interface cuda/impl/impl.h)
    add_executable(lud_cuda cuda/lud.cu cuda/impl/default.cu common/common.c)
    target_include_directories(lud_cuda PRIVATE common)
else()
    message(FATAL_ERROR "BACKEND '${BACKEND}' not available: upstream Rodinia has no HIP implementation (HIP pending)")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(lud_cuda PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)
# tools/golden: the CPU-reference gate (upstream's host check, off by default) and the capture of the factors
target_include_directories(lud_cuda PRIVATE ${HPCPERF_REPO_ROOT}/tools/golden)

if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # one plain run of the registry's default input (-s 256 -v; upstream's host recomposition does not run),
    # its captured factors checked against upstream's criterion max|A - L*U| <= 1e-4 by lud_residual_check.py
    add_test(NAME lud_run COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/verify.py
             --workdir ${CMAKE_CURRENT_BINARY_DIR}/lud-residual-ctest $<TARGET_FILE:lud_cuda> -s 256 -v)
    set_tests_properties(lud_run PROPERTIES TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: lud residual"
        FAIL_REGULAR_EXPRESSION "FAIL: lud residual;dismatch")
endif()
