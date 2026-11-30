# NPB EP

NAS Parallel Benchmarks Embarrassingly Parallel: Gaussian random-pair generation and tallying (CLASS=B).

## Source

Source suite: NPB-GPU (CUDA/EP/ep.cu, HIP/EP/ep.cpp)
Upstream repository: https://github.com/GMAP/NPB-GPU
Upstream commit: 3f12d84920ee315ab00ef283717c1e74b68f4d00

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
| `cuda/main.cu` | the **driver** (frozen; with `cuda/impl/`, formerly `cuda/ep.cu`): the class size print, `setup_gpu_device()` (device count, selection, properties), the poisoned outputs, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the verification of sx and sy against the class values, the results printout (sums, counts) and NPB's results block (`c_print_results`); `common/` and `cuda/npbparams.hpp` are the driver's (the implementation uses `common/`'s `randlc` too) |
| `cuda/impl/impl.h` | the **interface**: the class from `npbparams.hpp` (`M`), `NQ`, `Input {max_threads_per_block, warp_size}` (EP has no input data: only the two device limits the driver queried before the ROI), `Output {q, sx, sy, gc}` (the NQ annulus counts, the two sums of the gaussian deviates, the number of pairs), `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `ep_cuda`): the seed multiplier (host `randlc`), `setup_gpu` (launch configuration, allocation), the kernel, the copy of the per-block counts and sums to the host and their host reduction |
| `hip/main.cpp`, `hip/impl/` | the same layout for HIP (untested: no ROCm; `hip/npb.hpp` is the driver's -- it defines functions and globals, so `hip/impl/default.cpp` repeats the few macros it uses and links `randlc` from the driver's translation unit) |

Removed with the split: NPB's own timer (`timer_clear/start/stop/read`, around the kernel launch only; the results now print `CPU Time = 0.0000`, `Time in seconds = 0.00` and `Mop/s total = 0.00` -- the measured time is the ROI; the Mop/s division is guarded against the zero time, as ft's and mg's already were) and upstream's `PROFILING` table, with the CMake option `HPCPERF_NPB_PROFILING` (this benchmark no longer has it). The NPB parameter table (`GPU Kernel / Threads Per Block`) prints `npbparams.hpp`'s `EP_THREADS_PER_BLOCK`, the launch configuration the implementation starts from (upstream's `setup_gpu` falls back to the warp size above the device maximum, never on a current GPU). Kernel, launch configuration and the order of the device and host steps are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, class B and the class builds A and C, 2026-11-24) and the host reduction is the same double-precision source in the same order, so sx, sy and the counts are those of the pre-split build, up to the run-to-run order of the kernel's double `atomicAdd` into each block's partial sums, which the split does not change (not re-run: no GPU was used for the split). The class builds (`tools/inputs/npb_materialize_class.sh ep A|C`) copy `cuda/` with `cuda/impl/` and build the same two files.

## Build

```bash
source hpcperf_env.sh
cmake -S level1/ep -B build/ep/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/ep/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/ep -B build/ep/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/ep/hip
```

## Run

```bash
./build/ep/cuda/ep_cuda
```

## Validation

Built-in NPB verification (reference sums for the problem class); prints 'Verification = SUCCESSFUL'.

Run it via:

```bash
ctest --test-dir build/ep/cuda --output-on-failure
```

**Problem class.** The class is fixed at compile time: `cuda/npbparams.hpp` (and `hip/npbparams.hpp`) is the header upstream's `sys/setparams` generated for CLASS=B, so the default build is class B. The other classes of the registered inputs (below) are built as separate CUDA build directories with `tools/inputs/npb_materialize_class.sh ep <X>`: it copies `CMakeLists.txt`, `common/` and `cuda/` to `build/ep/cuda-class<X>/src`, replaces `cuda/npbparams.hpp` by `inputs/npbparams.<X>.hpp` (the class-B header with the class-specific defines set from upstream's setparams table), writes `materialize_manifest.json` (sha256 of every copied file) and builds `build/ep/cuda-class<X>/ep_cuda` with the default configuration (`-DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release`); the HIP port has class B only. The "Compile date", "NVCC version", "CUDA version", "CPU device" and "Compile options" lines of the results block print fixed strings of that generated header (`COMPILETIME "31 Aug 2026"`, `CS1`..`CS7`, e.g. `CFLAGS = -O3`), not the date or flags of this build (the uniform Level 1 flag set, [level1/README.md](../README.md)).

**Registered inputs: three size tiers (2026-11-24).** basis `work` (EP is compute-only, its footprint does not set the tier): m = upstream's default class B, s and l its neighbouring classes. The class stays a compile-time input (no driver change); niter is part of the class.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `class-a` | s | - | class A: M 28 (2^28 pairs) | 0.012 |
| `class-b` | m | - | class B: M 30 (the default build) | 0.047 |
| `class-c` | l | - | class C: M 32 | 0.188 |

The rule, the footprint formula and the fixed parameters: `inputs.yaml` (`tiers:`) and [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers".

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cpp` the same). EP has no input data: NPB generates its random numbers inside the computation. Before `HPCPERF_ROI_BEGIN_SYNC`: the class size print, `setup_gpu_device()` -- the input-independent device count/selection/properties query of NPB's `setup_gpu` -- the poisoned outputs and `cudaFree(0)` / `hipFree(0)` (device context); inside exactly `impl_run(in, out)`: the seed multiplier (host `randlc`), `setup_gpu` (launch geometry, device allocation), the one kernel launch, the copy-back of the per-block partial counts and sums (q, sx, sy) and their reduction on the host to sx, sy, the counts and gc (NPB's own timer covered the kernel launch only). Nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check (a pending or sticky error of the unchecked allocations, copies or launches exits 1), `impl_release()` (device frees), the verification of sx and sy against the class values (relative error <= 1e-8), the results printout and block. Not pure insertions: the device query moved to `setup_gpu_device()`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 793 (10 source files, cuda/ + common/: driver `main.cu` + `npbparams.hpp` 267, `common/` 301, `impl/impl.h` 17, `impl/default.cu` 208; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 1082 (11 source files, hip/ + common/: driver `main.cpp` + `npb.hpp` + `npbparams.hpp` 544, `common/` 301 (counted as before, though the HIP build does not compile it), `impl/impl.h` 17, `impl/default.cpp` 220)
