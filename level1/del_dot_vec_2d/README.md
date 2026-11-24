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

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cu` | the **driver** (frozen): the optional arguments, RAJAPerf's input (upstream setSize and the `ADomain` mesh; the node coordinates `x`, `y` from setMeshPositions_2d, the vector field `xdot`, `ydot` from `common/rp_common.hpp`'s ported DataUtils, `div` = 0, the real-zone list from setRealZones_2d) in host memory, the poisoned result buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `div`, the CPU reference (upstream Base_Seq, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {x, y, xdot, ydot, div, real_zones, half, ptiny, jp, array_length, n_real_zones, reps}`, `Output {div}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `del_dot_vec_2d_cuda`): the upstream Base_CUDA kernel, device allocation, the uploads of `x`, `y`, `xdot`, `ydot`, `div` and the real-zone list, the corner pointers of upstream's NDSET2D, the `reps` launches (blocks of 256 threads, upstream's default_gpu_block_size), the copy-back of `div` |
| `hip/main.cpp`, `hip/impl/` | byte-identical copies built as HIP (`common/rp_common.hpp` maps the CUDA runtime calls), comments aside (untested: no ROCm) |

The driver now keeps the input `div` and the result in separate host buffers (upstream updated `div` in place; the entries outside the real zones keep their initial 0.0, so an implementation returns them too); the result buffer is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. The port had no timer, so nothing timing-related was removed. Kernel code, launch configuration and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both sm_100 builds, 2026-11-24), so the outputs are bit-identical by construction (not re-run: no GPU was used for the split).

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

**Measurement markers.** One ROI entry (Level 1 rule), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` only the mesh coordinates `x`, `y`, the vector components `xdot`, `ydot`, `div` (zeros) and the real-zone index list, generated in host memory, the poisoned result buffer and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocation and upload of all six arrays, the `reps` kernel launches, `cudaGetLastError` and `cudaDeviceSynchronize`, and the copy-back of `div`; nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check, `impl_release()` (device frees), the golden capture of `div`, then `SKIP_VERIFY` -- or, only with `HPCPERF_CPU_REFERENCE=1`, the CPU reference and PASS/FAIL. Every runtime call of `impl_run` is wrapped in `GPU_CHECK` (prints `GPU error ...` and exits 1) and the driver checks `cudaDeviceSynchronize` / `cudaGetLastError` after the ROI, so a failed allocation, copy or launch exits 1. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 405 (4 source files, cuda/ + common/: driver `main.cu` 167, `common/rp_common.hpp` 120, `impl/impl.h` 23, `impl/default.cu` 95; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 405 (4 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: size
- fixed: reps 1 (pure repetition: every evaluation recomputes div at the real zones from the same x, y, xdot, ydot -- cuda/impl/impl.h `reps`, cuda/impl/default.cu:101)
- footprint: footprint = 5 x 8 B x nodes + 8 B x real zones (x, y, xdot, ydot, div; mesh from upstream setSize)
- default input: `size1400000-r1`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `size170000-r1` | s | size 170000, reps 1 | 7.9 |
| `size1400000-r1` | m | size 1400000, reps 1 | 64.4 |
| `size4200000-r1` | l | size 4200000, reps 1 | 192.8 |
