# MAT_MAT_SHARED

Shared-memory-tiled dense matrix-matrix multiply (upstream Base_CUDA variant).

## Source

Source suite: RAJAPerf (src/basic/MAT_MAT_SHARED.*)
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
| `cuda/main.cu` | the **driver** (frozen): the optional arguments, RAJAPerf's input (`A` = `B` = 1, or the probe data with `--probe`; `C` = 0) in host memory, the poisoned result buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `C`, the CPU reference (upstream Base_Seq, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {A, B, C, N, reps}`, `Output {C}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `mat_mat_shared_cuda`): the upstream Base_CUDA kernel, device allocation, the uploads of `A`, `B` and `C`, the `reps` launches (16 x 16 thread blocks, one per 16 x 16 tile of `C`; upstream's configuration), the copy-back of `C` |
| `hip/main.cpp`, `hip/impl/` | byte-identical copies built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls), comments aside (untested: no ROCm) |

The driver now keeps the input `C` and the result in separate host buffers (upstream updated `C` in place); the result buffer is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. The port had no timer, so nothing timing-related was removed. Kernel code, launch configuration and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both sm_100 builds, 2026-11-24), so the outputs are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/mat_mat_shared -B build/mat_mat_shared/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/mat_mat_shared/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/mat_mat_shared -B build/mat_mat_shared/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/mat_mat_shared/hip
```

## Run

```bash
./build/mat_mat_shared/cuda/mat_mat_shared_cuda   # optional: <N> <reps> [--probe]
```

Arguments (optional, positional): `N` = matrix edge (N x N `A`, `B` and `C`; default 1000), `reps` = number of kernel launches (default 5; each recomputes `C`); a third argument `--probe` selects the correctness-probe set-up data described below (never a performance input).

## Validation

Frozen golden reference ([tools/golden](../../tools/golden/hpcperf_golden.py)): every run captures the checked output `C` (f64[len]) and `hpcperf_golden.py check` compares it with the frozen B200 golden reference `reference/<input_id>.json` by the driver's own rule, max |g - r| / (1 + |r|) <= 1e-10 minus the B200 output's own deviation from the CPU reference (measured when the golden was frozen). The added driver's CPU reference (upstream Base_Seq variant with identical data initialization, compared element-wise by `compareArrays` in `common/rp_common.hpp`, |gpu - cpu| / (1 + |cpu|) <= 1e-10 for every element of every checked array, PASS/FAIL) runs only on the explicit offline request `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate the golden.

Run it via (one plain run of the registry's default input, then the golden check):

```bash
ctest --test-dir build/mat_mat_shared/cuda --output-on-failure
```

**Correctness probe (`probe-rand`).** Upstream's set-up data `A = B = 1` makes every element of `C` equal to `N`, so a constant fill (`C = N`) -- or any tiling, indexing or operand-order error that still sums `N` ones -- passes every performance input with error 0. The registry's correctness-probe input `probe-rand` (`mat_mat_shared_cuda 1000 5 --probe`; `inputs.yaml` `purpose: correctness-probe`: never timed, never the default) runs the same kernel on probe set-up data selected in `main` before the device copy (and identically for the CPU reference): `A` from upstream's own `initDataRandValue` (values in [0, 1]) and `B` from `initDataRandSign` (+-0.1 with random signs), so `A != B` and `B != A^T`. `C` then spans -8.5 .. 8.0; measured 2026-10-27 on the B200: the constant fill fails it (max rel err 1.0e3), swapped operands (`C = B A`) fail it (8.3), `--fmad=false` passes (3.9e-15); the CPU reference's deviation is 3.9e-15. ctest `mat_mat_shared_probe` runs it against its frozen reference `reference/probe-rand.json`. No output-based check can tell how many of the `reps` repetitions ran: each repetition recomputes the same `C`.

**Correctness switch.** By default the CPU reference is skipped: the benchmark prints `SKIP_VERIFY` (never PASS) and exits 0, so ctest, `tools/inputs` and `tools/timing` never run it and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs it (offline only; `HPCPERF_SKIP_VERIFY=1` still forces the skip); `HPCPERF_GOLDEN_DUMP=<dir>` captures the outputs ([tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h)).

**Measurement markers.** One ROI entry (Level 1 rule), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` only `A`, `B` (ones, or the probe data with `--probe`) and `C` (zeros), generated in host memory, the poisoned result buffer and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocation and upload of all three, the `reps` kernel launches, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of `C`; nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check, `impl_release()` (device frees), the golden capture of `C`, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call of `impl_run` is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1) and the driver checks `cudaDeviceSynchronize` / `cudaGetLastError` after the ROI, so a failed allocation, copy or launch exits 1. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 332 (4 source files, cuda/ + common/: driver `main.cu` 124, `common/rp_common.hpp` 120, `impl/impl.h` 16, `impl/default.cu` 72; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 332 (4 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24; correctness-probe inputs are unchanged.

- basis: footprint; scaled: size
- fixed: reps 1 (pure repetition: each repetition recomputes C = A B from the same A, B -- cuda/impl/default.cu:84)
- footprint: footprint = 3 x 8 B x size^2 (A, B, C); size a multiple of the 16-wide tile
- default input: `size1680-r1`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `size592-r1` | s | size 592, reps 1 | 8.0 |
| `size1680-r1` | m | size 1680, reps 1 | 64.6 |
| `size2896-r1` | l | size 2896, reps 1 | 192.0 |
