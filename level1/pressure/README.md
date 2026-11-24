# PRESSURE

Two-kernel hydrodynamics EOS pressure update (upstream Base_CUDA variant).

## Source

Source suite: RAJAPerf (src/apps/PRESSURE.*)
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
| `cuda/main.cu` | the **driver** (frozen): the optional arguments, RAJAPerf's input (the five arrays and four scalars of upstream setUp from `common/rp_common.hpp`'s ported DataUtils, or the probe data with `--probe` / `--probe-cutoffs`) in host memory, the two poisoned result buffers, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `bvc` and `p_new`, the CPU reference (upstream Base_Seq, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {compression, bvc, p_new, e_old, vnewc, cls, p_cut, pmin, eosvmax, size, reps}`, `Output {p_new, bvc}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `pressure_cuda`): the two upstream Base_CUDA kernels, device allocation, the uploads of the five arrays, the `reps` repetitions of the two launches (blocks of 256 threads, upstream's default_gpu_block_size), the copy-back of `p_new` and `bvc` |
| `hip/main.cpp`, `hip/impl/` | byte-identical copies built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls), comments aside (untested: no ROCm) |

The driver now keeps the inputs `bvc`, `p_new` and the results in separate host buffers (upstream updated them in place); the result buffers are poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. The port had no timer, so nothing timing-related was removed. Kernel code, launch configuration and the order of the device calls are upstream's; the SASS of both kernels is identical to the pre-split build's (cuobjdump of both sm_100 builds, 2026-11-24), so the outputs are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/pressure -B build/pressure/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/pressure/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/pressure -B build/pressure/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/pressure/hip
```

## Run

```bash
./build/pressure/cuda/pressure_cuda   # optional: <size> <reps> [--probe|--probe-cutoffs]
```

Arguments (optional, positional): `size` = number of elements (default 1000000), `reps` = repetitions of the two-kernel sequence (default 700; each recomputes the same outputs from unchanged inputs); a third argument `--probe` or `--probe-cutoffs` selects the correctness-probe set-up data described below (never a performance input).

## Validation

Frozen golden reference ([tools/golden](../../tools/golden/hpcperf_golden.py)): every run captures the checked outputs `bvc`, `p_new` (f64[size] each) and `hpcperf_golden.py check` compares them with the frozen B200 golden reference `reference/<input_id>.json` by the driver's own rule, max |g - r| / (1 + |r|) <= 1e-10 minus the B200 output's own deviation from the CPU reference (measured when the golden was frozen). The added driver's CPU reference (upstream Base_Seq variant with identical data initialization, compared element-wise by `compareArrays` in `common/rp_common.hpp`, |gpu - cpu| / (1 + |cpu|) <= 1e-10 for every element of every checked array, PASS/FAIL) runs only on the explicit offline request `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate the golden.

Run it via (one plain run of the registry's default input, then the golden check):

```bash
ctest --test-dir build/pressure/cuda --output-on-failure
```

**Correctness probe (`probe-randvalue`).** Upstream's set-up data (initData) gives `p_new = bvc * e_old` ~ 0.0117 < `p_cut` and `vnewc >= eosvmax` for every element, so every `p_new` is clamped to `pmin`: a constant fill (`p_new = pmin`) passes every performance input with error 0. The registry's correctness-probe input `probe-randvalue` (`pressure_cuda 1000000 700 --probe`; `inputs.yaml` `purpose: correctness-probe`: never timed, never the default) runs the same two kernels on probe set-up data selected in `setUp` only: `vnewc` from upstream's own `initDataRandValue` (values in [0, 1], same init count) and `p_cut`, `pmin` multiplied by 1e-2. Then 19.6% of the elements (`vnewc < eosvmax`) keep `p_new = bvc * e_old` (0.0115-0.0117) and the rest are clamped; measured 2026-10-27 on the B200: the constant fill fails it (max rel err 1.1e-2), `--fmad=false` passes (0); the CPU reference's deviation is 0. ctest `pressure_probe` runs it against its frozen reference `reference/probe-randvalue.json`. No output-based check can tell how many of the `reps` repetitions ran: each repetition recomputes the same outputs from unchanged inputs.

**The probe's cut-off scaling is a project choice, not an upstream parameter.** RAJAPerf has no input with random `vnewc` or other cut-offs; the 1e-2 factor on `p_cut` and `pmin` is this project's. Reason: unscaled, `|bvc * e_old|` (0.0115-0.0117) is below `p_cut` (0.196) for every element, so even with the random `vnewc` every `p_new` is zeroed and clamped to `pmin` -- a constant output again. Scaled, `p_cut` (1.96e-3) lies below every `|p_new|` and `pmin` (9.79e-4) below every unclamped value, so `vnewc >= eosvmax` alone decides which elements are zeroed and then clamped. Branch census (2026-10-28; a host replica of the committed bodies and `setUp`, extracted verbatim from `cuda/main.cu`, its `bvc` and `p_new` bit-identical to the GPU capture of every input listed):

| input | `\|p_new\| < p_cut` -> 0 | `vnewc >= eosvmax` -> 0 | `p_new < pmin` -> `pmin` | unclamped `p_new = bvc * e_old` | decided by the `p_cut` test alone |
|---|---|---|---|---|---|
| performance inputs (1e6, 4e6, 16e6) | 100% | 100% | 100% | 0% | 0% |
| `probe-randvalue` | 0% | 80.37% | 80.37% | 19.63% (0.011464-0.011750) | 0% |
| `probe-cutoffs` (below) | 1.68% | 80.37% | 82.04% | 17.96% (0.0019584-0.0230085) | 0.84% (8419 elements) |
| not registered: `initDataRandValue` without the scaling | 100% | 80.37% | 100% | 0% | 0% |

The `eosvmax` test is decided by `probe-randvalue` (and `probe-cutoffs`), the `pmin` clamp by every input. The last column counts the elements whose `p_new` changes when the `p_cut` test is dropped.

**Second correctness probe (`probe-cutoffs`, 2026-10-28).** On the performance inputs and `probe-randvalue` the `p_cut` test never decides an element (performance inputs: `vnewc >= eosvmax` zeroes the same elements; `probe-randvalue`: `|p_new| >= p_cut` everywhere), so a candidate without it passes them with error 0. The registry's second correctness-probe input `probe-cutoffs` (`pressure_cuda 1000000 700 --probe-cutoffs`; ctest `pressure_probe_cutoffs`, reference `reference/probe-cutoffs.json`) is `probe-randvalue` plus one set-up change: `e_old` from upstream's `initDataRandValue` as well (the helper reseeds `srand(4793)`, so `e_old` equals `vnewc` element-wise and the kept elements are those with `e_old < eosvmax`). On those, `p_new = bvc * e_old` spreads over [0, 0.023] and the `p_cut` test alone decides the 0.84% with `pmin <= p_new < p_cut`. Measured on the B200 against a scratch reference (2026-10-28): the candidate without the `p_cut` test passes `size1000000` and `probe-randvalue` (error 0) and fails `probe-cutoffs` (max rel err 9.8e-4); without the `eosvmax` test it fails both probes (1.1e-2, 0.116), without the `pmin` clamp every input; `--fmad=false` passes (0), the CPU reference's deviation is 0. The closest `|bvc * e_old|` lies 6.7e-6 (relative) from `p_cut` and 2.7e-5 from `pmin`, far beyond rounding. A larger `p_cut` share would need another cut-off scaling (1e-1: 8.4% decided, but only 2.9% unclamped); the probe keeps `probe-randvalue`'s 1e-2. The kernels and the timed loop are unchanged by both probes (CUDA and HIP sources diffed against the commit before them; the captures of the three performance inputs and of `probe-randvalue` are byte-identical to their committed references); the CPU reference calls the same `setUp(c, size, probe)` and passes on both probes with deviation 0.

**Correctness switch.** By default the CPU reference is skipped: the benchmark prints `SKIP_VERIFY` (never PASS) and exits 0, so ctest, `tools/inputs` and `tools/timing` never run it and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs it (offline only; `HPCPERF_SKIP_VERIFY=1` still forces the skip); `HPCPERF_GOLDEN_DUMP=<dir>` captures the outputs ([tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h)).

**Measurement markers.** One ROI entry (Level 1 rule), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` only `compression`, `bvc`, `p_new` (zeros), `e_old`, `vnewc` and four scalars (the probe data with `--probe` / `--probe-cutoffs`), generated in host memory, the two poisoned result buffers and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocation and upload of the five arrays, the `reps` repetitions of the two kernels, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of `p_new` and `bvc`; nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check, `impl_release()` (device frees), the golden capture of `bvc` and `p_new`, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call of `impl_run` is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1) and the driver checks `cudaDeviceSynchronize` / `cudaGetLastError` after the ROI, so a failed allocation, copy or launch exits 1. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 301 (4 source files, cuda/ + common/: driver `main.cu` 95, `common/rp_common.hpp` 120, `impl/impl.h` 23, `impl/default.cu` 63; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 301 (4 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24; correctness-probe inputs are unchanged.

- basis: footprint; scaled: size
- fixed: reps 1 (pure repetition: p_new is recomputed from the same compression, bvc, e_old, vnewc -- cuda/impl/default.cu:68)
- footprint: footprint = 5 arrays x 8 B x size
- default input: `size1700000-r1`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `size210000-r1` | s | size 210000, reps 1 | 8.0 |
| `size1700000-r1` | m | size 1700000, reps 1 | 64.8 |
| `size5000000-r1` | l | size 5000000, reps 1 | 190.7 |
