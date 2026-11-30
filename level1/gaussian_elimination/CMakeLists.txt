cmake_minimum_required(VERSION 3.24)
project(hpcperf_gaussian_elimination LANGUAGES CXX)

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
    # the frozen driver (cuda/gaussian.cu) + the implementation (cuda/impl/default.cu; interface cuda/impl/impl.h)
    add_executable(gaussian_elimination_cuda cuda/gaussian.cu cuda/impl/default.cu)
else()
    message(FATAL_ERROR "BACKEND '${BACKEND}' not available: upstream Rodinia has no HIP implementation (HIP pending)")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(gaussian_elimination_cuda PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)

if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # verify.py runs the benchmark and validates its output against a
    # CPU reference (see verify.py header for details)
    add_test(NAME gaussian_elimination_run COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/verify.py $<TARGET_FILE:gaussian_elimination_cuda> ${CMAKE_CURRENT_SOURCE_DIR}/data/matrix208.txt)
    set_tests_properties(gaussian_elimination_run PROPERTIES TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS"
        FAIL_REGULAR_EXPRESSION "FAIL")
endif()
