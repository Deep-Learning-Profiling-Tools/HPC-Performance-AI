# HotSpot3D

3D thermal simulation of stacked chip layers.

## Source

Source suite: Rodinia (cuda/hotspot3D, data/hotspot3D)
Upstream repository: https://github.com/HPC-FAIR/rodinia_3.1
Upstream commit: 366b283456506ef2fe2c2b7dc5e83e941ffc5524

## Verified Environment

GCC/G++ 13.3.0 (conda, pinned) | C++20 | CMake 3.28.4 | Ninja 1.13.2 | Python 3.12.3
CUDA Toolkit 13.2 (nvcc 13.2.78, /usr/local/cuda) | NVIDIA B200 (sm_100), driver 595.58.03
HIP/ROCm: source + build config present where noted, unverified (no AMD GPU available)

Reproduce the toolchain from the repository root: `./setup_env.sh` then
`source hpcperf_env.sh` (all user-space versions are pinned in environment.yml).

## Backends

CUDA: working (configure + build + run + validation verified on B200)
HIP: pending (upstream provides no HIP implementation)

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `cuda/3D.cu` | the **driver** (frozen; with `cuda/impl/`): the arguments, the chip constants and the cell's capacitance, resistances and time step derived from them, reading the power and temperature files into host memory (or generating them, `--gen <seed>`, below), the host copy of the input for the CPU reference, the poisoned result field, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `tempOut`, the CPU reference `computeTempCPU` (`HPCPERF_CPU_REFERENCE=1` only) and output.out |
| `cuda/impl/impl.h` | the **interface**: `Input {power, temp, nx, ny, nz, Cap, Rx, Ry, Rz, dt, numiter}`, `Output {temp}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `hotspot_3d_cuda`; formerly `cuda/opt1.cu`, which `3D.cu` #included): the kernel `hotspotOpt1`, the stencil coefficients, device allocation, the uploads, the `numiter` launches (64 x 4 threads per block, upstream's only launch configuration), the copy-back of the final iterate |

Upstream's timer around the iterations (`get_time`, the `Time: <s> (s)` line and the `cudaDeviceSynchronize` that only served it) is removed; the copy-back that follows synchronizes anyway. `3D.cu` keeps its line numbers up to line 162 in `usage` (the `#include "opt1.cu"` line became `#include "impl/impl.h"`; the `--gen` form of 2026-11-24 added lines only from there on: three usage lines, a few lines in `main`, the generator after `main`), so the citations of `cuda/3D.cu` up to line 162 below and in `inputs.yaml` stay valid (the golden blocks' `:221`, meant for the accuracy call, was already off after the driver split -- the call was at line 236, now 251; the golden blocks are not edited here). Kernel, host-side coefficients and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the field is unchanged by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/hotspot_3d -B build/hotspot_3d/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/hotspot_3d/cuda
```

## Run

```bash
./build/hotspot_3d/cuda/hotspot_3d_cuda 64 8 100 level1/hotspot_3d/data/power_64x8 level1/hotspot_3d/data/temp_64x8 output.out
python3 tools/golden/hpcperf_golden.py run level1/hotspot_3d g64-l8-i100   # the same run, checked against its frozen reference
# offline only (the CPU reference; what tools/golden make runs once):
HPCPERF_CPU_REFERENCE=1 python3 level1/hotspot_3d/verify.py ./build/hotspot_3d/cuda/hotspot_3d_cuda 64 8 100 level1/hotspot_3d/data/power_64x8 level1/hotspot_3d/data/temp_64x8
# a generated grid (the size tiers below):
./build/hotspot_3d/cuda/hotspot_3d_cuda 832 8 100 --gen 1 output.out
```

**Generated grids (`--gen <seed>`, 2026-11-24).** In place of `<powerFile> <tempFile>`: the driver generates the power map and the initial temperature in host memory before the ROI (`hs3d_generate`, after `main` in `cuda/3D.cu`). Rodinia has no hotspot3D generator; its `data/hotspot3D` files hold an independent uniform value per cell, power in [0, 1) W and temperature in [320, 340) K (the vendored 64x8 files: mean / stdev 0.5007 / 0.2897 and 329.99 / 5.758). The generator reproduces that content model: cell c (layout index) gets u = the top 24 bits of the c-th output of SplitMix64 started at seed * 2^32 + stream (0 power, 1 temperature) / 2^24, power = u, temperature = (float)(320 + 20 u) -- integer arithmetic and one rounding, the same bytes on every platform (checked 2026-11-24 at 320x320x8, seed 1: power 1e-6 .. 0.999999, mean 0.5004, stdev 0.2885; temperature 320.00003 .. 339.99997, mean 330.004, stdev 5.769). The form checks its values (rows/cols a positive multiple of 64 as `impl/impl.h` requires, layers >= 2, iterations >= 1, seed 0 .. 2^32-1, cells within `int`): an invalid one exits 2 with a message. The file form is unchanged.

## Inputs (size tiers, 2026-11-24)

The performance inputs are three size tiers by device footprint (rule: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"; per-input definitions in `inputs.yaml`); they replaced `g64-l8-i100` / `g64-l8-i1000` / `g64-l8-i10000`. The correctness probe `g64-l8-i50-amp10` is unchanged.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `g320-l8-i100-gen1` (default) | s | - | grid 320, layers 8, iterations 100, `--gen 1` | 9.375 |
| `g832-l8-i100-gen1` | m | - | grid 832, layers 8, iterations 100, `--gen 1` | 63.375 |
| `g1344-l8-i100-gen1` | l | - | grid 1344, layers 8, iterations 100, `--gen 1` | 165.375 |

Footprint = 3 x 4 x grid^2 x layers bytes (the power map, two temperature buffers). Layers 8 and 100 iterations are upstream's run (`3D 512 8 100`); grid is a multiple of 64. l is 1344, not the nearer 1472: up to grid 1384 upstream's fixed time step keeps the explicit scheme stable (8 ce + 5 ct <= 2, ce = 1.30e-7 grid^2, ct = 5.3e-4), at 1472 the 100 steps would amplify the checkerboard mode ~1e10-fold. The tiers have no frozen golden reference yet, so ctest `hotspot_3d_run` (which runs the registry's default input) reports a missing reference until one is made.

## Validation

Golden reference (tools/golden): a plain run captures the GPU temperature field `tempOut` (f32, rows x cols x layers; `HPCPERF_GOLDEN_DUMP`) and `hpcperf_golden.py check` compares it with the frozen B200 reference `reference/<input>.json` under two rules that must both hold: RMSE <= 1e-2 - d0, i.e. the built-in check's threshold (verify.py enforces the CPU-reference RMSE 'Accuracy' <= 1e-2) minus the golden's own RMSE d0 from `computeTempCPU` (measured once when the reference was frozen), and a per-element gate max |a - g| <= 5e-2 K - d0 (not upstream: the RMSE over 32768 elements alone lets one element be off by ~1.8 K; measured 2026-10-28, also on the corrected output: 23 legitimate implementations stay within 3.9e-3 / 9.3e-3 / 1.13e-2 K at i100 / i1000 / i10000, so for spread deviations the RMSE stays the tighter rule). The CPU reference runs only on the explicit offline request below; `hpcperf_golden.py make` runs it through verify.py (which then prints PASS/FAIL; without `HPCPERF_CPU_REFERENCE=1` verify.py finds no 'Accuracy' line and reports FAIL). `tempOut` is the temperature after `iterations` time steps on the GPU and in the CPU reference alike ("Fix: final iterate" below; upstream returned iterate numiter-1). ctest runs `hpcperf_golden.py run` on the registry's default input (until 2026-11-24 `g64-l8-i100`, the same 64x8 grid, 100 iterations as the former verify.py ctest; now the s tier, see "Inputs"); the `check:` block of `inputs.yaml` does the same for every registered input. Committed input is the upstream 64x8 grid; the canonical 512x8 files (~42 MB) are not committed for repository size reasons and can be taken from upstream data/hotspot3D.

Run it via:

```bash
ctest --test-dir build/hotspot_3d/cuda --output-on-failure   # hotspot_3d_run (g64-l8-i100) and hotspot_3d_probe
```

**Correctness probe (`g64-l8-i50-amp10`).** At `g64-l8-i10000` the field is within ~1.2 K of its steady state, and the steady state of the explicit scheme does not depend on the time step: one skipped iteration changes `tempOut` by 6.3e-4 RMSE, 15 skipped iterations by 9.5e-3, and a time-consistent run with 2, 4 or 8 times larger steps (N/2, N/4, N/8 launches) by <= 5.4e-3 RMSE / 8.9e-3 K max -- all inside the legitimate envelope (6.5e-3 RMSE / 1.13e-2 K, essentially the golden's own f32 drift; measured 2026-10-28 on the B200, on the corrected output), so they pass; `g64-l8-i100` also passes the 2-step version (4.6e-3 RMSE, 1.4e-2 K) and only `g64-l8-i1000` fails it (2.1x). The registry's correctness-probe input (`inputs.yaml` `purpose: correctness-probe`: never timed, never the default) runs the same kernel for 50 steps on upstream's power map and upstream's initial temperature with its fluctuations about 330 K amplified tenfold (`data/temp_64x8_amp10`, written byte-reproducibly by `data/gen_temp_amp10.py`; `--check` verifies the committed file), i.e. far from steady state. Its own golden spec adds a per-element limit equal to the upstream RMSE budget, max |a - g| <= 1e-2 K - d0: 23 legitimate implementations stay <= 2.1e-3 K, while one skipped iteration -- also the final launch, or upstream's former copy-back of iterate N-1 -- deviates by 0.57 K, N/2 launches with 2 dt (time-consistent) by 0.063 K, N/4 with 4 dt by 0.18 K, the top or bottom layer skipped in the final launch by ~1.0 K, f16 / bf16 state by 5.9 / 32 K, an in-place (single-buffer) update by 1.5e-2 K, and a single element off by more than 9.4e-3 K fails; the closest wrong variant measured (x neighbours across a tile edge read from the previous iterate) fails narrowly (1.2e-2 K). ctest `hotspot_3d_probe` runs it against its frozen reference. A skipped final launch (= iterate N-1) also fails `g64-l8-i100` and `g64-l8-i1000` (RMSE 0.125 / 0.077, limit 9.9e-3); at `g64-l8-i10000` one step (6.3e-4 RMSE) is below the legitimate f32 envelope and passes, as above.

**Fix: final iterate (HPC-Performance-AI, 2026-10-28, requested by the owners once the semantics were confirmed; CUDA, the only backend).** `iterations` is the number of explicit time steps and the output is the temperature after them: the usage text says `<iteration> - number of iterations` (cuda/3D.cu:159), both solvers perform exactly `numiter` launches / sweeps, the 2D HotSpot of the same suite returns the buffer of its last step (Rodinia 3.1 `cuda/hotspot/hotspot.cu:241-250,331`: `return dst`, `cudaMemcpy(MatrixOut, MatrixTemp[ret], ...)`; `openmp/hotspot/hotspot_openmp.cpp:317`: `writeoutput((1&sim_time) ? result : temp, ...)`), and HeCBench (ORNL/HeCBench@23714d9: `d_sel = (iterations & 01) ? d_tIn : d_tOut` in `src/hotspot3D-{cuda,hip,sycl}`, the same selection in `-omp`) had to change this benchmark's copy-back so that its GPU result agrees with the CPU reference at odd N (even N still returns N-1 there). Upstream was wrong on both sides: `hotspot_opt1` (now `impl_run`) swaps the device pointers after every launch (cuda/impl/default.cu:87-93, formerly cuda/opt1.cu:86-92), so after the loop `tIn_d` holds iterate N and `tOut_d` iterate N-1, and it copied back `tOut_d` (for N = 1 the unchanged input); `computeTempCPU` swaps only its local pointer copies (cuda/3D.cu:127-129), so the caller's `answer` held iterate N for odd N and N-1 for even N. The two sides agreed only for even N; upstream's own check failed at every odd N (Accuracy 0.13 / 0.12 / 0.077 at N = 1 / 99 / 1001, limit 1e-2), and upstream's committed sample outputs (`{cuda,openmp,opencl}/hotspot3D/output.out`, `3D 512 8 100`) hold iterate 99. Now the implementation (`impl_run`, formerly `hotspot_opt1`; cuda/impl/default.cu:98) copies back `tIn_d` and `computeTempCPU` copies its final iterate into the caller's buffer when the last swap left it in the other one: both return iterate N for every N >= 1 (`iterations` < 1 is not a registered input; there the CPU reference's do-while still runs one sweep, as upstream). Nothing else changes: the device code is identical (cuobjdump SASS of the fixed and the unfixed build), the launches and upstream's timed loop are unchanged (the ROI of that time, the iterations only: 36.91 ms median at `g64-l8-i10000` before and after), and the copy-back stays one device-to-host copy of the same size, after upstream's timer (since the Level 1 rule it is the last step inside the ROI, see below). Evidence (B200, 2026-10-28): a `--fmad=false` build's `tempOut` is bit-identical to a float32 NumPy emulation of N steps in the kernel's summation order at N = 1, 2, 3, 99, 100, 101, 999, 1000, 1001, 9999, 10000 and on the probe data at N = 1, 2, 49, 50, 51 (the unfixed build: iterate N-1 at every N), the CPU reference is bit-identical to the same emulation in its own summation order (unfixed: iterate N-1 at even N), and the default build's output at N is bit-identical to the unfixed build's output at N+1, i.e. exactly one time step later; against a float64 NumPy implementation of the same scheme (coefficients from the code) the fixed output deviates by the f32 drift only (RMSE 2.4e-5 / 8.2e-4 / 2.7e-3 / 5.8e-3 at N = 1 / 100 / 1000 / 10000, 4.3e-4 on the probe; one step is 0.13 / 0.12 / 0.077 / 6.3e-4 / 0.22). Upstream's check now passes at every N tested (Accuracy 1.4e-5 to 1.4e-4). Because the output changed, the frozen references of all four inputs are re-made from the fixed build (`make --replace`).

**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (no 'Accuracy' line) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/3D.cu`: before `HPCPERF_ROI_BEGIN_SYNC` reading the power and temperature files (or generating them, `--gen`, 2026-11-24), the host copy of the input for the CPU reference, the poisoned result field and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the stencil coefficients, the device allocations, the uploads, the `numiter` launches and the copy-back of the final iterate. No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a failed allocation, launch or copy exits 1), `impl_release()` (device frees), the golden capture of `tempOut`, the CPU reference (`HPCPERF_CPU_REFERENCE=1` only) and output.out -- skipped in a measurement run (`HPCPERF_SKIP_OUTPUT=1`, set by tools/timing and `hpcperf_inputs.py measure`; the file lies outside the ROI and only lengthened the run; ctest and the checks never set it). Not a pure insertion besides the final-iterate fix above: upstream's timer and its `Time:` line are removed (2026-11-24). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 282 (3 source files, cuda/ + common/: driver `3D.cu` 180, `impl/impl.h` 19, `impl/default.cu` 83; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: - (pending)
