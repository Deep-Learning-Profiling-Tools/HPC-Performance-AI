# level1/hpcperf_level1_flags.cmake -- the ONE set of build flags of every Level 1 benchmark.
#
# All Level 1 benchmarks build with the same flags, not with the per-benchmark flags of their upstream
# suites (decision 2026-11-24). A speed-up of a benchmark must come from changing the application, never
# from its compile flags, so no level1/<b>/CMakeLists.txt sets compiler flags, definitions, OpenMP or CUDA
# architectures of its own (tools/timing/tests/run_all.sh, test 9b, checks this). Program configuration
# that an upstream Makefile passed as -D lives in the source instead (needleman_wunsch: TRACEBACK).
#
# Every level1/<b>/CMakeLists.txt includes this file right after project():
#     list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/..)
#     include(hpcperf_level1_flags)
# A copy of a benchmark outside level1/ (tools/inputs/npb_materialize_class.sh) passes
# -DCMAKE_MODULE_PATH=<repository>/level1.
#
#   build type          Release unless given: -O3 -DNDEBUG for C, C++, CUDA and HIP
#   language level      C++20, CUDA C++20, HIP C++20 (C: the compiler's default)
#   GPU code            CUDA: -use_fast_math -- device single precision only (flush-to-zero, approximate
#                       division, square root and transcendentals, fused multiply-add); double precision
#                       and host code are unaffected. HIP: -ffast-math for the device compilation only
#                       (-Xarch_device; UNTESTED: no ROCm on the reference machine)
#   host code           IEEE arithmetic: no -ffast-math, no -march, no OpenMP
#   CUDA architecture   native (the GPU of the build node) unless CMAKE_CUDA_ARCHITECTURES or CUDAARCHS
#                       is given -- for the whole build, never per benchmark
#   CUDA host compiler  the configure's C++ compiler, passed to nvcc as -ccbin: host code never depends on
#                       the PATH at build time (a daxpy binary was once compiled by the system GCC 14.2.1
#                       while every other benchmark used GCC 13.3.0)
#   not used            OpenMP; -restrict (a global no-alias assertion: restrict belongs in the source);
#                       -G, -lineinfo, debug information
# Flags from the environment (CFLAGS, CXXFLAGS, CUDAFLAGS, HIPFLAGS -- e.g. conda's -march=nocona) or a
# cache entry are replaced by the values below.
#
# HPCPERF_REPO_ROOT is set to the repository root (derived from this file's location), for the include
# paths of tools/timing/roi and tools/golden.

get_filename_component(HPCPERF_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

foreach(_hpcperf_lang C CXX CUDA HIP)
    set(CMAKE_${_hpcperf_lang}_FLAGS_RELEASE "-O3 -DNDEBUG")
endforeach()
set(CMAKE_C_FLAGS "")
set(CMAKE_CXX_FLAGS "")
set(CMAKE_CUDA_FLAGS "-use_fast_math")
set(CMAKE_HIP_FLAGS "-Xarch_device -ffast-math")

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND CMAKE_CXX_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH
        "nvcc host compiler (level1/hpcperf_level1_flags.cmake: the configure's C++ compiler)")
endif()
