# LTIMES

Discrete-ordinates transport moment update phi(z,g,m) += ell(m,d) * psi(z,g,d) (upstream Base_CUDA variant; RAJA views expressed as raw layout-preserving indexing).

## Source

Source suite: RAJAPerf (src/apps/LTIMES.*)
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
| `cuda/main.cu` | the **driver** (frozen): the optional arguments, RAJAPerf's input (`phi` = 0, `ell`, `psi` from `common/rp_common.hpp`'s ported DataUtils; num_z from `size`) in host memory, the poisoned result buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `phi`, the CPU reference (upstream Base_Seq, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {phi, ell, psi, num_d, num_g, num_m, num_z, reps}`, `Output {phi}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `ltimes_cuda`): the upstream Base_CUDA kernel, device allocation, the uploads of `phi`, `ell` and `psi`, the `reps` launches (32 x 4 x 2 thread blocks over m, g, z; upstream's configuration for block size 256), the copy-back of `phi` |
| `hip/main.cpp`, `hip/impl/` | byte-identical copies built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls), comments aside (untested: no ROCm) |

The driver now keeps the input `phi` and the result in separate host buffers (upstream updated `phi` in place); the result buffer is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. The port had no timer, so nothing timing-related was removed. Kernel code, launch configuration and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both sm_100 builds, 2026-11-24), so the outputs are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/ltimes -B build/ltimes/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/ltimes/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/ltimes -B build/ltimes/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/ltimes/hip
```

## Run

```bash
./build/ltimes/cuda/ltimes_cuda   # optional: <size> <reps>
```

Arguments (optional, positional): `size` = target size (default 1000000), from which the zone count is num_z = max((size + 96) / 192, 1) (integer division; num_d = 6, num_g = 32 and num_m = 25 are fixed, so `phi` has 800 * num_z elements); `reps` = number of kernel launches (default 50); every launch adds `ell * psi` to `phi` again, so `phi` depends on `reps`.

## Validation

Frozen golden reference ([tools/golden](../../tools/golden/hpcperf_golden.py)): every run captures the checked output `phi` (f64[philen]) and `hpcperf_golden.py check` compares it with the frozen B200 golden reference `reference/<input_id>.json` by the driver's own rule, max |g - r| / (1 + |r|) <= 1e-10 minus the B200 output's own deviation from the CPU reference (measured when the golden was frozen). The added driver's CPU reference (upstream Base_Seq variant with identical data initialization, compared element-wise by `compareArrays` in `common/rp_common.hpp`, |gpu - cpu| / (1 + |cpu|) <= 1e-10 for every element of every checked array, PASS/FAIL) runs only on the explicit offline request `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate the golden.

Run it via (one plain run of the registry's default input, then the golden check):

```bash
ctest --test-dir build/ltimes/cuda --output-on-failure
```

**Correctness switch.** By default the CPU reference is skipped: the benchmark prints `SKIP_VERIFY` (never PASS) and exits 0, so ctest, `tools/inputs` and `tools/timing` never run it and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs it (offline only; `HPCPERF_SKIP_VERIFY=1` still forces the skip); `HPCPERF_GOLDEN_DUMP=<dir>` captures the outputs ([tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h)).

**Measurement markers.** One ROI entry (Level 1 rule), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` only `phi` (zeros), `ell` and `psi`, generated in host memory, the poisoned result buffer and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocation and upload of all three, the `reps` kernel launches, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of `phi`; nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check, `impl_release()` (device frees), the golden capture of `phi`, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call of `impl_run` is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1) and the driver checks `cudaDeviceSynchronize` / `cudaGetLastError` after the ROI, so a failed allocation, copy or launch exits 1. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 265 (4 source files, cuda/ + common/: driver `main.cu` 70, `common/rp_common.hpp` 120, `impl/impl.h` 19, `impl/default.cu` 56; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 265 (4 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: size
- fixed: reps 50 (accumulating: every launch adds ell x psi into phi -- cuda/impl/default.cu:64; owner decision 2026-11-24)
- footprint: footprint = 8 B x (NM NG nz + ND NM + ND NG nz) (phi, ell, psi; nz from upstream setSize)
- default input: `size1600000`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `size200000` | s | size 200000, reps 50 | 7.9 |
| `size1600000` | m | size 1600000, reps 50 | 63.1 |
| `size4900000` | l | size 4900000, reps 50 | 193.2 |
