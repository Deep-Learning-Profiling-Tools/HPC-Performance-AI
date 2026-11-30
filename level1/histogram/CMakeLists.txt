cmake_minimum_required(VERSION 3.24)
project(hpcperf_histogram LANGUAGES CXX)

# the uniform Level 1 build flags (level1/hpcperf_level1_flags.cmake); no per-benchmark flags
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(hpcperf_level1_flags)

# Backend selection: CUDA (default) or HIP
set(BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BACKEND PROPERTY STRINGS CUDA HIP)

include(CTest)

# Versions (inputs.yaml `versions:`): one executable per version, histogram_<version>_<backend> = the frozen driver
# <backend>/main + the implementation <backend>/impl/<version>. The version is chosen only by which implementation
# is linked -- the same flags and definitions for every version.
set(HPCPERF_VERSIONS smem gmem)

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
    set(_t histogram_${_v}_${_hpcperf_be})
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
    # one smoke test per version and genre: the version's executable on the s-tier input of that genre in inputs.yaml
    # (one genre, --i=1; tools/timing/cases/level1.tsv measures these tests, so they must be one input and one variant
    # of the task -- upstream's run line --i=100 without --genre timed all three genres x 100 pure repeats in one ROI)
    # must exit 0 (a device error exits 1). The golden comparison of the captured outputs is not wired per version here.
    set(_hpcperf_smoke_uchar1 --genre=uchar1 --width=3584 --height=2016 --i=1 --entropy=0)
    set(_hpcperf_smoke_uchar4 --genre=uchar4 --width=1920 --height=1080 --i=1 --entropy=0)
    set(_hpcperf_smoke_float4 --genre=float4 --width=896 --height=504 --i=1 --entropy=0)
    foreach(_v IN LISTS HPCPERF_VERSIONS)
        foreach(_g uchar1 uchar4 float4)
            add_test(NAME histogram_${_v}_${_g} COMMAND histogram_${_v}_${_hpcperf_be} ${_hpcperf_smoke_${_g}})
            set_tests_properties(histogram_${_v}_${_g} PROPERTIES TIMEOUT 600)
        endforeach()
    endforeach()
endif()
