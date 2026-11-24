# NPB CG

NAS Parallel Benchmarks Conjugate Gradient: smallest eigenvalue estimate of a sparse SPD matrix (CLASS=B).

## Source

Source suite: NPB-GPU (CUDA/CG/cg.cu, HIP/CG/cg.cpp)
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
| `cuda/main.cu` | the **driver** (frozen; with `cuda/impl/`, formerly `cuda/cg.cu`): the class detection, NPB's input generation (`randlc` seed, `makea` / `sparse` / `sprnvc` / `vecset`, the column-index shift) in host memory, `setup_gpu_device()` (device count, selection, properties), the poisoned outputs, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the per-iteration report, the zeta verification against the class value and NPB's results block (`c_print_results`); `common/` and `cuda/npbparams.hpp` are the driver's |
| `cuda/impl/impl.h` | the **interface**: the class from `npbparams.hpp` (`NA`, `NONZER`, `NITER`, `SHIFT`; `NZ`, `NAZ`), `Input {colidx, rowstr, a, max_threads_per_block, warp_size}` (the CSR matrix and the two device limits the driver queried before the ROI), `Output {rnorm, zeta}` (NITER values each), `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `cg_cuda`): the start vectors, `setup_gpu` (launch configuration, allocation, uploads), the NITER outer iterations (`conj_grad_gpu` with its 25 CG steps, the eleven kernels and the host-side sums of the per-block partial results, zeta, the normalization) |
| `hip/main.cpp`, `hip/impl/` | the same layout for HIP (untested: no ROCm; `hip/npb.hpp` is the driver's) |

Removed with the split: NPB's own timer of the timed section (`timer_clear/start/stop/read`; the results block now prints `Time in seconds = 0.00` and `Mop/s total = 0.00` -- the measured time is the ROI) and upstream's per-kernel `PROFILING` timers and table, with the CMake option `HPCPERF_NPB_PROFILING` (this benchmark no longer has it); the unused host `conj_grad` (the start-up iteration that called it was already removed under the Level 1 rule). The iteration printout moved out of the timed loop: the implementation stores ||r|| and zeta of every iteration in the output and the driver prints the same table after the ROI. The NPB parameter table (`Parameters = GPU Kernel / Threads Per Block`) prints `npbparams.hpp`'s `CG_THREADS_PER_BLOCK_ON_KERNEL_*`, the launch configuration the implementation starts from (upstream's `setup_gpu` falls back to the warp size above the device maximum, never on a current GPU). Kernels, launch configuration and the order of the device and host steps are upstream's; all 13 kernels' SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24) and the host arithmetic is the same IEEE double-precision source (no fast-math, no FMA in either build), so zeta is bit-identical by construction (not re-run: no GPU was used for the split). The class builds (`tools/inputs/npb_materialize_class.sh cg W|A`) copy `cuda/` with `cuda/impl/` and build the same two files.

## Build

```bash
source hpcperf_env.sh
cmake -S level1/cg -B build/cg/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/cg/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/cg -B build/cg/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/cg/hip
```

## Run

```bash
./build/cg/cuda/cg_cuda
```

## Validation

Built-in NPB verification (reference zeta for the problem class); prints 'Verification = SUCCESSFUL'.

Run it via:

```bash
ctest --test-dir build/cg/cuda --output-on-failure
```

**Problem class.** The class is fixed at compile time: `cuda/npbparams.hpp` (and `hip/npbparams.hpp`) is the header upstream's `sys/setparams` generated for CLASS=B, so the default build is class B. The other classes of the registered inputs (below) are built as separate CUDA build directories with `tools/inputs/npb_materialize_class.sh cg <X>`: it copies `CMakeLists.txt`, `common/` and `cuda/` to `build/cg/cuda-class<X>/src`, replaces `cuda/npbparams.hpp` by `inputs/npbparams.<X>.hpp` (the class-B header with the class-specific defines set from upstream's setparams table), writes `materialize_manifest.json` (sha256 of every copied file) and builds `build/cg/cuda-class<X>/cg_cuda` with the default configuration (`-DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release`); the HIP port has class B only. The "Compile date", "NVCC version", "CUDA version", "CPU device" and "Compile options" lines of the results block print fixed strings of that generated header (`COMPILETIME "31 Aug 2026"`, `CS1`..`CS7`, e.g. `CFLAGS = -O3`), not the date or flags of this build (the uniform Level 1 flag set, [level1/README.md](../README.md)).

**Registered inputs: three size tiers (2026-11-24).** basis `class`: the official classes closest to the 8 / 64 / 192 MiB footprint targets; E exceeds the port's 32-bit int indexing. The class stays a compile-time input (no driver change); niter is part of the class.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `class-w` | s | - | class W: NA 7000, NONZER 8, NITER 15, SHIFT 12 | 6.8 |
| `class-a` | m | - | class A: NA 14000, NONZER 11, NITER 15, SHIFT 20 | 23.7 |
| `class-b` | l | - | class B: NA 75000, NONZER 13, NITER 75, SHIFT 60 (the default build) | 171.4 |

The rule, the footprint formula and the fixed parameters: `inputs.yaml` (`tiers:`) and [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers".

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` the matrix generation `makea` and the column-index shift (untimed in NPB), `setup_gpu_device()` -- the input-independent device count/selection/properties query of NPB's `setup_gpu` -- the poisoned outputs and `cudaFree(0)` / `hipFree(0)` (device context); inside exactly `impl_run(in, out)`: the start vectors, `setup_gpu` (launch geometry, device allocation, upload of the matrix and the vectors), and the NITER iterations (75 for class B) of `conj_grad_gpu`, the norms and the normalisation, with partial reductions copied to and summed on the host (kernels two, four, six, nine, ten). Nothing is excluded (the per-iteration report, formerly excluded inside the ROI, is printed after it). After `HPCPERF_ROI_END_SYNC`: a device-error check (a pending or sticky error of the unchecked allocations, copies or launches exits 1), `impl_release()` (device frees), the per-iteration report, the zeta verification against the class value (relative error <= 1e-10), the results block. Not pure insertions: NPB's untimed start-up iteration (one host `conj_grad`) is removed, and with it upstream's second start-vector reset (x = 1, zeta = 0), which only undid that iteration; the device query moved to `setup_gpu_device()`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 1601 (10 source files, cuda/ + common/: driver `main.cu` + `npbparams.hpp` 582, `common/` 301, `impl/impl.h` 19, `impl/default.cu` 699; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 1878 (11 source files, hip/ + common/: driver `main.cpp` + `npb.hpp` + `npbparams.hpp` 859, `common/` 301 (counted as before, though the HIP build does not compile it), `impl/impl.h` 19, `impl/default.cpp` 699)

## Notes

Single-program benchmark of ~1.6k LOC (CUDA, 1601; see LOC) -- large for Level 1 but under the ~2000 guideline, which counts the CUDA source; the HIP port, 2019 lines before the split, is 1878 now. Recorded per instructions.
