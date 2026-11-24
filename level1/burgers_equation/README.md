# Burgers Equation

2D viscous Burgers equation solver (finite differences, explicit time stepping).

## Source

Source suite: HeCBench (src/burger-cuda, src/burger-hip)
Upstream repository: https://github.com/ORNL/HeCBench
Upstream commit: 23714d9980070bc5543e99c11fd93ee6f79c6947
Licence files: `LICENSE` (HeCBench, BSD 3-Clause) and `LICENSE.burger` (MIT licence, Copyright (c) 2020 Soumya Sen,
for the Burgers solver code)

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
| `cuda/main.cu` | the **driver** (frozen): the arguments (`dim_x dim_y nt [--probe]`) and the grid size guard, the coordinates and the initial fields `u`, `v`, `u_new`, `v_new` in host memory (with `--probe` the moved `v` hat), upstream's constants (`nu`, `del_t`, `del_x`, `del_y`), the poisoned result buffers, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `du` and `dv`, the serial CPU solver (`HPCPERF_CPU_REFERENCE=1` only) and the prints; `idx(i,j)` for its host loops |
| `cuda/impl/impl.h` | the **interface**: `Input {u, v, u_new, v_new, x_points, y_points, num_itrs, nu, del_t, del_x, del_y}`, `Output {u, v}`, `impl_run`, `impl_release`; the row-major field layout |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `burgers_equation_cuda`): the four kernels `core`, `bound_h`, `bound_v`, `update` (formerly `common/kernels.h`, removed), device allocation, the four uploads, the `nt` time steps (blocks of 16 x 16 threads for `core`, 256 for the others: upstream's only configuration), the copy-back of `u` and `v` |
| `hip/` | the same layout for HIP (untested: no ROCm; all three files CRLF like upstream's `hip/main.cu`, the launches keep upstream HIP's `hipLaunchKernelGGL`) |

The result buffers `du`, `dv` are poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. Upstream's chrono timer, the two `cudaDeviceSynchronize` that only served it and its "Total kernel execution time" print are gone. Kernels and the order of the device calls are upstream's; the SASS of the four kernels and the host code of `probe_initial_v` are identical to the pre-split build's (cuobjdump / objdump of both B200 builds, 2026-11-24), so `du` and `dv` are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/burgers_equation -B build/burgers_equation/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/burgers_equation/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/burgers_equation -B build/burgers_equation/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/burgers_equation/hip
```

## Run

```bash
./build/burgers_equation/cuda/burgers_equation_cuda 8200 8100 100
```

## Validation

Golden reference (tools/golden): a plain run captures the GPU solution fields `du` and `dv` (f64, dim_x * dim_y each; `HPCPERF_GOLDEN_DUMP`) and `hpcperf_golden.py check` compares them with the frozen B200 reference `reference/<input>.json`: max |a - g| <= 1e-6 - d0 per field, i.e. upstream's tolerance against the serial CPU solver minus the golden's own deviation d0 from that solver (measured once when the reference was frozen). The serial CPU solver itself (prints PASS/FAIL) runs only on the explicit offline request below. ctest runs `hpcperf_golden.py run` on the registry's default input (`x8200-y8100-t100`, the former ctest arguments); the `check:` block of `inputs.yaml` does the same for every registered input.

Run it via:

```bash
ctest --test-dir build/burgers_equation/cuda --output-on-failure
```


**Correctness probe (`probe-x820-y810-t100`).** Upstream's initial condition gives `u` and `v` the same hat and the two equations are identical when `u == v`, so `du == dv` bit for bit on every performance input (the frozen references carry the same sha256 for both): computing `u` and copying it to `v`, or swapping `u` and `v` in the advection terms of `v`, passes them. The registry's correctness-probe input `probe-x820-y810-t100` (`burgers_equation_cuda 820 810 100 --probe`; `inputs.yaml` `purpose: correctness-probe`: never timed, never the default) runs the same four kernels on a 1/10-per-axis grid of the upstream run with a non-symmetric initial condition, set in set-up only (`probe_initial_v`, after upstream's initialisation and identically before the serial CPU solver): `v`'s hat moved by +0.25 in x (2 on 0.75 < x < 1.25, 0.5 < y < 1), `u` unchanged. Measured 2026-10-27 on the B200: `u` copied to `v` fails it (max abs err `dv` 1.0, `du` 1.7e-2), the swapped advection velocities fail it (`dv` 1.7e-2), `--fmad=false` passes (2.2e-16); the CPU solver's deviation is 2.2e-16. ctest `burgers_equation_probe` runs it against its frozen reference `reference/probe-x820-y810-t100.json`. The HIP port carries the same set-up switch (untested: no ROCm).

**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (never PASS/FAIL) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Grid size limits (2026-11-24 fix, CUDA and HIP).** Upstream computed the element count and the byte size as `int` products (the byte size overflows from 268,435,456 elements on; 16400 x 16200 already needs 99% of `INT_MAX` bytes). Both are now 64-bit, and grids the `int` kernels cannot index or launch are refused before any allocation (`error: grid ... refused`, exit 2): `dim_x >= 3`, `3 <= dim_y <= 1048562` (at most 65535 blocks of 16 rows) and `dim_x * dim_y <= 2147483392` (`INT_MAX - 255`). Every registered input passes unchanged.

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the coordinate arrays and the initial fields `u`, `v`, `u_new`, `v_new` set in host memory (with `--probe` also the moved `v` hat), the poisoned result buffers and `cudaFree(0)` (`hipFree(0)`), the device context; inside exactly `impl_run(in, out)` -- the four device allocations, the four uploads, the `nt` time steps (four kernels each) and the copy-back of `u` and `v`; nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: a device-error check (the implementation's calls are unchecked, as upstream's; a pending allocation, launch or copy error prints `CUDA error: ...` and exits 1), `impl_release()` (device frees), the golden capture of `du` and `dv`, and the serial CPU solver only with `HPCPERF_CPU_REFERENCE=1`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 311 (3 source files, cuda/ + common/: driver `main.cu` 170, `impl/impl.h` 22, `impl/default.cu` 119; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 311 (3 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24; correctness-probe inputs are unchanged.

- basis: footprint; scaled: dim_x, dim_y
- fixed: steps 100 (the time steps, upstream default)
- footprint: footprint = 4 x 8 B x X x Y (u, v, u_new, v_new) at upstream's 8200:8100 aspect
- default input: `x2526-y2494-t100`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `x516-y510-t100` | s | dim_x 516, dim_y 510, steps 100 | 8.0 |
| `x1460-y1442-t100` | m | dim_x 1460, dim_y 1442, steps 100 | 64.2 |
| `x2526-y2494-t100` | l | dim_x 2526, dim_y 2494, steps 100 | 192.3 |
