cmake_minimum_required(VERSION 3.24)
project(hpcperf_all_pairs_distance LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

# Versions (inputs.yaml `versions:`): one executable per version, all_pairs_distance_<version>_<backend> = the
# frozen driver <backend>/main + the implementation <backend>/impl/<version>. The version is chosen only by which
# implementation is linked -- the same flags and definitions for every version.
set(HPCPERF_VERSIONS k1 k2 k3)

if(BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    set(_hpcperf_be cuda)
    set(_hpcperf_ext cu)
elseif(BACKEND STREQUAL "HIP")
    enable_language(HIP)
    set(_hpcperf_be hip)
    set(_hpcperf_ext cu)
else()
    message(FATAL_ERROR "Unknown BACKEND '${BACKEND}'; expected CUDA or HIP")
endif()

foreach(_v IN LISTS HPCPERF_VERSIONS)
    set(_t all_pairs_distance_${_v}_${_hpcperf_be})
    set(_srcs ${_hpcperf_be}/main.${_hpcperf_ext} ${_hpcperf_be}/impl/${_v}.${_hpcperf_ext})
    add_executable(${_t} ${_srcs})
    if(BACKEND STREQUAL "HIP")
        set_source_files_properties(${_srcs} PROPERTIES LANGUAGE HIP)
    endif()
    # tools/timing ROI markers: header-only and a no-op unless measured (tools/timing/roi/README.md)
    target_include_directories(${_t} PRIVATE ${HPCPERF_REPO_ROOT}/tools/timing/roi)
    # tools/golden: CPU-reference gate (off by default) and output capture (tools/golden/README.md)
    target_include_directories(${_t} PRIVATE ${HPCPERF_REPO_ROOT}/tools/golden)
endforeach()

if(BUILD_TESTING)
    # one smoke test per version: its executable on the registry's default input (n1024-iter1: one iteration of the
    # 1024-instance problem; upstream's run line was 10000 pure repeats of the 224-instance problem, and
    # tools/timing/cases/level1.tsv measures this test) must exit 0 (a device error exits 1). The golden comparison of
    # the captured outputs is not wired per version here; the registered inputs (inputs.yaml) are the size tiers.
    foreach(_v IN LISTS HPCPERF_VERSIONS)
        add_test(NAME all_pairs_distance_${_v}_run COMMAND all_pairs_distance_${_v}_${_hpcperf_be} 1 1024)
        set_tests_properties(all_pairs_distance_${_v}_run PROPERTIES TIMEOUT 600)
    endforeach()
endif()
