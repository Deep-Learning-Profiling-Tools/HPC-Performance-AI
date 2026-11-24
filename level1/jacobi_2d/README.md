# POLYBENCH_JACOBI_2D

2D 5-point Jacobi relaxation, A/B ping-pong (upstream Base_CUDA variant).

## Source

Source suite: RAJAPerf (src/polybench/POLYBENCH_JACOBI_2D.*)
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
cmake -S level1/jacobi_2d -B build/jacobi_2d/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/jacobi_2d/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/jacobi_2d -B build/jacobi_2d/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/jacobi_2d/hip
```

## Run

```bash
./build/jacobi_2d/cuda/jacobi_2d_cuda   # optional: <N> <reps>
```

Arguments (optional, positional): `N` = grid edge including the boundary (N x N arrays `A` and `B`; default 1002), `reps` = repetitions (default 2000); each repetition is one A -> B and one B -> A sweep over the (N-2) x (N-2) interior points (two launches).

## Validation

Frozen golden reference ([tools/golden](../../tools/golden/hpcperf_golden.py)): every run captures the checked outputs `A`, `B` (f64[len] each) and `hpcperf_golden.py check` compares them with the frozen B200 golden reference `reference/<input_id>.json` by the driver's own rule, max |g - r| / (1 + |r|) <= 1e-10 minus the B200 output's own deviation from the CPU reference (measured when the golden was frozen). The added driver's CPU reference (upstream Base_Seq variant with identical data initialization, compared element-wise by `compareArrays` in `common/rp_common.hpp`, |gpu - cpu| / (1 + |cpu|) <= 1e-10 for every element of every checked array, PASS/FAIL) runs only on the explicit offline request `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate the golden.

Run it via (one plain run of the registry's default input, then the golden check):

```bash
ctest --test-dir build/jacobi_2d/cuda --output-on-failure
```

**Correctness switch.** By default the CPU reference is skipped: the benchmark prints `SKIP_VERIFY` (never PASS) and exits 0, so ctest, `tools/inputs` and `tools/timing` never run it and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs it (offline only; `HPCPERF_SKIP_VERIFY=1` still forces the skip); `HPCPERF_GOLDEN_DUMP=<dir>` captures the outputs ([tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h)).

**Measurement markers.** The region of interest `tools/timing` measures is marked with `hpcperf_roi.h` in `cuda/main.cu`; `hip/main.cpp` is a byte-identical copy built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls to HIP), so the HIP placement is the same. One entry, Level 1 rule: before `HPCPERF_ROI_BEGIN_SYNC` only `A` and `B`, generated in host memory, and `cudaFree(0)` (device context); inside, the device allocation and upload of both, the `reps` x 2 launches, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of `A` and `B`; nothing is excluded and no timer runs (the port prints none). After `HPCPERF_ROI_END_SYNC`: the golden capture of `A` and `B`, the device frees, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call inside the ROI is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1), so a failed allocation, copy or launch exits 1. Driver changes: insertions only (`cudaFree(0)` and the two markers); a no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 213 (2 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 213 (2 source files, hip/ + common/)
