cmake_minimum_required(VERSION 3.24)
project(hpcperf_pathfinder LANGUAGES CXX)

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
    # the frozen driver (cuda/pathfinder.cu) + the implementation (cuda/impl/default.cu; interface cuda/impl/impl.h)
    add_executable(pathfinder_cuda cuda/pathfinder.cu cuda/impl/default.cu)
else()
    message(FATAL_ERROR "BACKEND '${BACKEND}' not available: upstream Rodinia has no HIP implementation (HIP pending)")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(pathfinder_cuda PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)
# tools/golden: CPU-reference gate (off by default) and output capture (tools/golden/README.md)
target_include_directories(pathfinder_cuda PRIVATE ${HPCPERF_REPO_ROOT}/tools/golden)

if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # one plain run of the registry's default input (no CPU reference: verify.py is used only once, offline,
    # by hpcperf_golden.py make), its output compared with the frozen B200 golden reference (reference/<input>.json)
    add_test(NAME pathfinder_run COMMAND ${Python3_EXECUTABLE} ${HPCPERF_REPO_ROOT}/tools/golden/hpcperf_golden.py
             run ${CMAKE_CURRENT_SOURCE_DIR} --exe $<TARGET_FILE:pathfinder_cuda> --workdir ${CMAKE_CURRENT_BINARY_DIR}/golden-ctest)
    set_tests_properties(pathfinder_run PROPERTIES TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: golden check"
        FAIL_REGULAR_EXPRESSION "FAIL: golden check")
endif()
