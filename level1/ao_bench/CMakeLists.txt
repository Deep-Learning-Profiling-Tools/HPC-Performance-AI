cmake_minimum_required(VERSION 3.24)
project(hpcperf_ao_bench LANGUAGES CXX)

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
    add_executable(ao_bench_cuda cuda/main.cu cuda/impl/default.cu)
    set(_hpcperf_target ao_bench_cuda)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    add_executable(ao_bench_hip hip/main.cu hip/impl/default.cu)
    set_source_files_properties(hip/main.cu hip/impl/default.cu PROPERTIES LANGUAGE HIP)
    set(_hpcperf_target ao_bench_hip)
else()
    message(FATAL_ERROR "Unknown BACKEND '${BACKEND}'; expected CUDA or HIP")
endif()

# tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
target_include_directories(${_hpcperf_target} PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)

if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # verify.py runs the renderer twice: checks PPM structure, non-degeneracy,
    # and run-to-run determinism (upstream provides no reference output), then
    # (--reference) that the image is byte-identical to the frozen reference image
    # of this input -- the registry's check_ppm.py check
    add_test(NAME ao_bench_run COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/verify.py $<TARGET_FILE:${_hpcperf_target}> 100
             --reference ${CMAKE_CURRENT_SOURCE_DIR}/reference/iter100.sha256)
    set_tests_properties(ao_bench_run PROPERTIES TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: aobench image check"
        FAIL_REGULAR_EXPRESSION "FAIL")
endif()
