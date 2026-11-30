# POLYBENCH_FLOYD_WARSHALL

All-pairs shortest paths by Floyd-Warshall on an N x N matrix of non-negative edge weights, with the kernel of upstream RAJAPerf POLYBENCH_FLOYD_WARSHALL (upstream body and Base_CUDA kernel): launch k computes `D_k[i][j] = min(D_{k-1}[i][j], D_{k-1}[i][k] + D_{k-1}[k][j])` over the whole matrix, k = 0 .. N-1, each launch reading the previous launch's matrix (`D_{-1}` = the input `pin`). **Task redefinition (2026-11-29, the user's decision, class E).** Upstream's launches all read the same `pin` and overwrote `pout`, so its result was the single relaxation of step N-1 and the first N-1 launches were dead work (85 % of the l-tier ROI in the 2026-11-24 tier campaign); now the steps are chained through two device matrices used in turn, the result is the shortest-path matrix, and the weights are RAJAPerf's `initDataRandValue` (uniform in [0, 1]) because `initDataRandSign`'s negative values form negative cycles, on which the recurrence diverges towards -inf. The kernel's code and launch configuration are unchanged; the work per launch and the number of launches are those of upstream. Earlier description, for the record: the Floyd-Warshall relaxation step of upstream RAJAPerf POLYBENCH_FLOYD_WARSHALL (upstream body and Base_CUDA kernel): each launch computes `pout[i][j] = min(pin[i][j], pin[i][k] + pin[k][j])` for one `k` over the whole N x N matrix. The kernel reads only `pin` (upstream's `initDataRandSign` values, about half negative) and overwrites `pout`, so the checked `pout` is the last launch's single relaxation (k = N-1) of `pin` -- it does not depend on `reps` or on the earlier launches, and it is not an all-pairs shortest-path result.

## Source

Source suite: RAJAPerf (src/polybench/POLYBENCH_FLOYD_WARSHALL.*)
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
| `cuda/main.cu` | the **driver** (frozen): the optional arguments, the edge weights (`pin` from `common/rp_common.hpp`'s ported initDataRandValue, non-negative) in host memory, the poisoned result buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `pout`, the CPU reference (upstream Base_Seq, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {pin, N, reps}`, `Output {pout}` (the shortest-path matrix), `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `floyd_warshall_cuda`): the upstream Base_CUDA kernel, device allocation of two matrices, the upload of `pin`, the N chained launches per repetition (32 x 8 thread blocks, upstream's configuration), the copy-back of `pout` |
| `hip/main.cpp`, `hip/impl/` | byte-identical copies built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls), comments aside (untested: no ROCm) |

The driver keeps the result in its own host buffer (upstream updated `pout` in place; since 2026-11-29 there is no input `pout`); the result buffer is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. The port had no timer, so nothing timing-related was removed. Kernel code, launch configuration and the order of the device calls are upstream's; the kernel's SASS was identical to the pre-split build's (cuobjdump of both sm_100 builds, 2026-11-24); the 2026-11-29 task redefinition changed the input data and the chaining of the launches, not the kernel.

## Build

```bash
source hpcperf_env.sh
cmake -S level1/floyd_warshall -B build/floyd_warshall/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/floyd_warshall/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/floyd_warshall -B build/floyd_warshall/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/floyd_warshall/hip
```

## Run

```bash
./build/floyd_warshall/cuda/floyd_warshall_cuda   # optional: <N> <reps>
```

Arguments (optional, positional): `N` = matrix edge (N x N weights; default 1000), `reps` = repetitions (default 8; every registered input uses 1); each repetition uploads `pin` and launches the kernel N times, k = 0 .. N-1, each launch reading the previous one's matrix.

## Validation

Frozen golden reference ([tools/golden](../../tools/golden/hpcperf_golden.py)): every run captures the checked output `pout` (f64[len]) and `hpcperf_golden.py check` compares it with the frozen B200 golden reference `reference/<input_id>.json` by the driver's own rule, max |g - r| / (1 + |r|) <= 1e-10 minus the B200 output's own deviation from the CPU reference (measured when the golden was frozen). The added driver's CPU reference (upstream Base_Seq variant with identical data initialization, compared element-wise by `compareArrays` in `common/rp_common.hpp`, |gpu - cpu| / (1 + |cpu|) <= 1e-10 for every element of every checked array, PASS/FAIL) runs only on the explicit offline request `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate the golden. It runs 8 reps of the N^3 loop on one core (6.3 s measured on dgx003, 2026-10-26; this README said ~1 minute before).

Run it via (one plain run of the registry's default input, then the golden check):

```bash
ctest --test-dir build/floyd_warshall/cuda --output-on-failure
```

**Correctness switch.** By default the CPU reference is skipped: the benchmark prints `SKIP_VERIFY` (never PASS) and exits 0, so ctest, `tools/inputs` and `tools/timing` never run it and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs it (offline only; `HPCPERF_SKIP_VERIFY=1` still forces the skip); `HPCPERF_GOLDEN_DUMP=<dir>` captures the outputs ([tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h)).

**Measurement markers.** One ROI entry (Level 1 rule), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` only `pin` (non-negative weights), generated in host memory, the poisoned result buffer and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocation of two matrices, the upload of `pin`, the N chained launches per repetition, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of the result; nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check, `impl_release()` (device frees), the golden capture of `pout`, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call of `impl_run` is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1) and the driver checks `cudaDeviceSynchronize` / `cudaGetLastError` after the ROI, so a failed allocation, copy or launch exits 1. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 238 (4 source files, cuda/ + common/: driver `main.cu` 59, `common/rp_common.hpp` 120, `impl/impl.h` 15, `impl/default.cu` 44; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 238 (4 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: size (task redefined 2026-11-29: chained Floyd-Warshall steps, non-negative weights; the inputs were renamed with it)
- fixed: reps 1 (pure repetition: every repetition runs the whole Floyd-Warshall from the uploaded weights)
- footprint: 2 x 8 B x size^2 (the two matrices the steps use in turn)
- default input: `n1000-r1`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `n1000-r1` | s | size 1000, reps 1 | 15.3 |
| `n2048-r1` | m | size 2048, reps 1 | 64.0 |
| `n3544-r1` | l | size 3544, reps 1 | 191.6 |

The tiers of 2026-11-24 (`size1000-r1`, `size2048-r1`, `size3544-r1`: the same sizes of the single-relaxation task on `initDataRandSign` data) were replaced with the task on 2026-11-29.
