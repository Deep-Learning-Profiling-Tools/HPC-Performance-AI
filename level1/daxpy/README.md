# DAXPY

Double-precision a*x + y vector update (upstream Base_CUDA variant).

## Source

Source suite: RAJAPerf (src/basic/DAXPY.*)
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
| `cuda/main.cu` | the **driver** (frozen): the optional arguments, RAJAPerf's input (`y` = 0, `x`, `a` from `common/rp_common.hpp`'s ported DataUtils) in host memory, the poisoned result buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `y`, the CPU reference (upstream Base_Seq, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {y, x, a, size, reps}`, `Output {y}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `daxpy_cuda`): the upstream Base_CUDA kernel, device allocation, the uploads of `y` and `x`, the `reps` launches (blocks of 256 threads, upstream's only configuration), the copy-back of `y` |
| `hip/main.cpp`, `hip/impl/` | byte-identical copies built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls), comments aside (untested: no ROCm) |

The driver now keeps the input `y` and the result in separate host buffers (upstream updated `y` in place); the result buffer is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. The port had no timer, so nothing timing-related was removed. Kernel and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so `y` is bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/daxpy -B build/daxpy/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/daxpy/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/daxpy -B build/daxpy/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/daxpy/hip
```

## Run

```bash
./build/daxpy/cuda/daxpy_cuda   # optional: <size> <reps>
```

Arguments (optional, positional): `size` = vector length (default 1000000), `reps` = number of kernel launches (default 500); every launch adds `a * x` to `y` once more, so `y` depends on `reps`.

## Validation

Frozen golden reference ([tools/golden](../../tools/golden/hpcperf_golden.py)): every run captures the checked output `y` (f64[size]) and `hpcperf_golden.py check` compares it with the frozen B200 golden reference `reference/<input_id>.json` by the driver's own rule, max |g - r| / (1 + |r|) <= 1e-10 minus the B200 output's own deviation from the CPU reference (measured when the golden was frozen). The added driver's CPU reference (upstream Base_Seq variant with identical data initialization, compared element-wise by `compareArrays` in `common/rp_common.hpp`, |gpu - cpu| / (1 + |cpu|) <= 1e-10 for every element of every checked array, PASS/FAIL) runs only on the explicit offline request `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate the golden.

Run it via (one plain run of the registry's default input, then the golden check):

```bash
ctest --test-dir build/daxpy/cuda --output-on-failure
```

**Correctness switch.** By default the CPU reference is skipped: the benchmark prints `SKIP_VERIFY` (never PASS) and exits 0, so ctest, `tools/inputs` and `tools/timing` never run it and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs it (offline only; `HPCPERF_SKIP_VERIFY=1` still forces the skip); `HPCPERF_GOLDEN_DUMP=<dir>` captures the outputs ([tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h)).

**Measurement markers.** One ROI entry (Level 1 rule), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` only `y` (zeros), `x` and the scalar `a`, generated in host memory, the poisoned result buffer and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocation and upload of `y` and `x`, the `reps` kernel launches, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of `y`; nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check, `impl_release()` (device frees), the golden capture of `y`, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call of the implementation is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1), so a failed allocation, copy or launch exits 1. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 232 (4 source files, cuda/ + common/: driver `main.cu` 58, `common/rp_common.hpp` 120, `impl/impl.h` 16, `impl/default.cu` 38; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 232 (4 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: size
- fixed: reps 500 (accumulating: every launch updates y += a * x in place, so each repetition reads the previous one's y -- cuda/impl/default.cu; owner decision 2026-11-24)
- footprint: footprint = 16 B x size (x, y doubles); the three inputs registered in 2026-10 fall into s / m / l and are kept unchanged
- default input: `size1000000`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `size1000000` | s | size 1000000, reps 500 | 15.3 |
| `size4000000` | m | size 4000000, reps 500 | 61.0 |
| `size16000000` | l | size 16000000, reps 500 | 244.1 |
