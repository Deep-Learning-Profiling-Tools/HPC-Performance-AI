# DEL_DOT_VEC_2D

Divergence of a vector field on a staggered 2D mesh over an indirection list (upstream Base_CUDA variant).

## Source

Source suite: RAJAPerf (src/apps/DEL_DOT_VEC_2D.*, src/apps/AppsData.*)
Upstream repository: https://github.com/LLNL/RAJAPerf
Upstream commit: b0f1cd36afd7c2ac57fcb1dc676012be28fb1327

## Verified Environment

GCC/G++ 13.3.0 (conda, pinned) | C++20 | CMake 3.28.4 | Ninja 1.13.2 | Python 3.12.3
CUDA Toolkit 13.2 (nvcc 13.2.78, /usr/local/cuda) | NVIDIA B200 (sm_100), driver 595.58.03
HIP/ROCm: source + build config present where noted, unverified (no AMD GPU available)

Reproduce the toolchain from the repository root: `./setup_env.sh` then
`source hpcperf_env.sh` (all user-space versions are pinned in environment.yml).

## Backends

CUDA: working (configure + build + run + validation verified on B200)
HIP: extracted, untested (no AMD GPU / ROCm on the development machine)

## Build

```bash
source hpcperf_env.sh
cmake -S level1/del_dot_vec_2d -B build/del_dot_vec_2d/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/del_dot_vec_2d/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/del_dot_vec_2d -B build/del_dot_vec_2d/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/del_dot_vec_2d/hip
```

## Run

```bash
./build/del_dot_vec_2d/cuda/del_dot_vec_2d_cuda   # optional: <size> <reps>
```

Arguments (optional, positional): `size` = target number of zones (default 1000000; upstream setSize: a square mesh with floor(sqrt(size) + sqrt(2)) nodes per dimension, 1000 x 1000 real zones by default), `reps` = number of kernel launches (default 100; each recomputes `div` from the same inputs).

## Validation

Frozen golden reference ([tools/golden](../../tools/golden/hpcperf_golden.py)): every run captures the checked output `div` (f64[array_length]) and `hpcperf_golden.py check` compares it with the frozen B200 golden reference `reference/<input_id>.json` by the driver's own rule, max |g - r| / (1 + |r|) <= 1e-10 minus the B200 output's own deviation from the CPU reference (measured when the golden was frozen). The added driver's CPU reference (upstream Base_Seq variant with identical data initialization, compared element-wise by `compareArrays` in `common/rp_common.hpp`, |gpu - cpu| / (1 + |cpu|) <= 1e-10 for every element of every checked array, PASS/FAIL) runs only on the explicit offline request `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate the golden.

Run it via (one plain run of the registry's default input, then the golden check):

```bash
ctest --test-dir build/del_dot_vec_2d/cuda --output-on-failure
```

**Correctness switch.** By default the CPU reference is skipped: the benchmark prints `SKIP_VERIFY` (never PASS) and exits 0, so ctest, `tools/inputs` and `tools/timing` never run it and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs it (offline only; `HPCPERF_SKIP_VERIFY=1` still forces the skip); `HPCPERF_GOLDEN_DUMP=<dir>` captures the outputs ([tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h)).

**Measurement markers.** The region of interest `tools/timing` measures is marked with `hpcperf_roi.h` in `cuda/main.cu`; `hip/main.cpp` is a byte-identical copy built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls to HIP), so the HIP placement is the same. One entry, Level 1 rule: before `HPCPERF_ROI_BEGIN_SYNC` only the mesh coordinates `x`, `y`, the vector components `xdot`, `ydot`, `div` (zeros) and the real-zone index list, generated in host memory, and `cudaFree(0)` (device context); inside, the device allocation and upload of all six arrays, the `reps` kernel launches, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of `div`; nothing is excluded and no timer runs (the port prints none). After `HPCPERF_ROI_END_SYNC`: the golden capture of `div`, the device frees, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call inside the ROI is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1), so a failed allocation, copy or launch exits 1. Driver changes: insertions only (`cudaFree(0)` and the two markers); a no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 326 (2 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 326 (2 source files, hip/ + common/)
