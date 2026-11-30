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

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cu` | the **driver** (frozen): the optional arguments, RAJAPerf's input (`A`, `B` from `common/rp_common.hpp`'s ported DataUtils) in host memory, the two poisoned result buffers, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `A` and `B`, the CPU reference (upstream Base_Seq, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {A, B, N, reps}`, `Output {A, B}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `jacobi_2d_cuda`): the two upstream Base_CUDA kernels, device allocation, the uploads of `A` and `B`, the `reps` x 2 launches (32 x 8 thread blocks, upstream's configuration), the copy-back of `A` and `B` |
| `hip/main.cpp`, `hip/impl/` | byte-identical copies built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls), comments aside (untested: no ROCm) |

The driver now keeps the inputs `A`, `B` and the results in separate host buffers (upstream updated them in place); the result buffers are poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. The port had no timer, so nothing timing-related was removed. Kernel code, launch configuration and the order of the device calls are upstream's; the SASS of both kernels is identical to the pre-split build's (cuobjdump of both sm_100 builds, 2026-11-24), so the outputs are bit-identical by construction (not re-run: no GPU was used for the split).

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

**Measurement markers.** One ROI entry (Level 1 rule), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` only `A` and `B`, generated in host memory, the two poisoned result buffers and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocation and upload of both, the `reps` x 2 launches, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of `A` and `B`; nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check, `impl_release()` (device frees), the golden capture of `A` and `B`, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call of `impl_run` is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1) and the driver checks `cudaDeviceSynchronize` / `cudaGetLastError` after the ROI, so a failed allocation, copy or launch exits 1. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 255 (4 source files, cuda/ + common/: driver `main.cu` 67, `common/rp_common.hpp` 120, `impl/impl.h` 16, `impl/default.cu` 52; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 255 (4 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: size
- fixed: reps 2000 = the Jacobi iterations (each repetition sweeps A -> B -> A from the previous state -- cuda/impl/default.cu:59; upstream default)
- footprint: footprint = 2 x 8 B x size^2 (A, B)
- default input: `size1002`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `size1002` | s | size 1002, reps 2000 | 15.3 |
| `size2048` | m | size 2048, reps 2000 | 64.0 |
| `size3548` | l | size 3548, reps 2000 | 192.1 |
