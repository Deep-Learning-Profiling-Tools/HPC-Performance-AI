# NPB FT

NAS Parallel Benchmarks FT: 3D FFT-based spectral PDE solver (CLASS=B).

## Source

Source suite: NPB-GPU (CUDA/FT/ft.cu, HIP/FT/ft.cpp)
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
| `cuda/main.cu` | the **driver** (frozen; with `cuda/impl/`, formerly `cuda/ft.cu`): NPB's `setup` (iteration count, header), `setup_gpu_device()` (device count, selection, properties), the poisoned output, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the per-iteration checksum lines, `verify()` against the class checksums (relative error <= 1e-12) and NPB's results block (`c_print_results`); `common/` and `cuda/npbparams.hpp` are the driver's (the implementation uses `common/`'s `dcomplex` and `randlc` too) |
| `cuda/impl/impl.h` | the **interface**: the class from `npbparams.hpp` (`NX`, `NY`, `NZ`, `NTOTAL`, `MAXDIM`, `NITER_DEFAULT`), `Input {max_threads_per_block, warp_size}` (FT has no input data: only the two device limits the driver queried before the ROI), `Output {sums}` (NITER_DEFAULT+1 `dcomplex`, `sums[1..niter]` the checksums), `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `ft_cuda`): `setup_gpu` (launch configuration, allocation, the zeroed checksum array), the index map, the initial conditions, the FFT tables, the forward 3-D FFT, the niter evolve / inverse 3-D FFT / checksum iterations and the copy of the checksums to the host |
| `hip/main.cpp`, `hip/impl/` | the same layout for HIP (untested: no ROCm; `hip/npb.hpp` is the driver's -- it defines functions and globals, so `hip/impl/default.cpp` repeats the macros and the `dcomplex` type it uses and links `randlc` from the driver's translation unit) |

Removed with the split: NPB's own timer (`timer_clear/start/stop/read`, from after `setup_gpu` to after `verify()`; the results block now prints `Time in seconds = 0.00` and `Mop/s total = 0.00` -- the measured time is the ROI) and upstream's per-kernel `PROFILING` timers and table, with the CMake option `HPCPERF_NPB_PROFILING` (this benchmark no longer has it); with them the ten `cudaDeviceSynchronize()` calls that only made those timers measure the kernels (one after each of the nine kernel launches of `cffts1_gpu` / `cffts2_gpu` / `cffts3_gpu`, one in `evolve_gpu`; every launch goes to the default stream, which orders them, and the copy of the checksums synchronizes) -- the one after the three set-up steps (index map, initial conditions, FFT tables) is upstream's join of that section and stays; the dead host wrapper `init_ui_gpu` (its only caller, NPB's untimed start-up pass, was already removed under the Level 1 rule; the pre-split build warned #177 about it) -- its kernel `init_ui_gpu_kernel` stays, unchanged and not launched; the never-referenced host arrays `twiddle`, `u0`, `u1` and `dims` (the GPU port keeps those arrays on the device only). The NPB parameter table (`GPU Kernel / Threads Per Block`) prints `npbparams.hpp`'s `FT_THREADS_PER_BLOCK_ON_*` (the init ui row included), the launch configuration the implementation starts from (upstream's `setup_gpu` falls back to the warp size above the device maximum, never on a current GPU). Kernels, launch configuration and the order of the device and host steps are upstream's; all 14 kernels' SASS is identical to the pre-split build's (cuobjdump of both B200 builds, class B and the class builds A and C, 2026-11-24) and the host code of the computation is the same double-precision source, so the checksums are those of the pre-split build, up to the run-to-run order of `checksum_gpu_kernel`'s double `atomicAdd` of the block sums, which the split does not change (not re-run: no GPU was used for the split). The class builds (`tools/inputs/npb_materialize_class.sh ft S|W|A`) copy `cuda/` with `cuda/impl/` and build the same two files.

## Build

```bash
source hpcperf_env.sh
cmake -S level1/ft -B build/ft/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/ft/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/ft -B build/ft/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/ft/hip
```

## Run

```bash
./build/ft/cuda/ft_cuda
```

## Validation

Built-in NPB verification (reference checksums per iteration); prints 'Verification = SUCCESSFUL'.

Run it via:

```bash
ctest --test-dir build/ft/cuda --output-on-failure
```

**Problem class.** The class is fixed at compile time: `cuda/npbparams.hpp` (and `hip/npbparams.hpp`) is the header upstream's `sys/setparams` generated for CLASS=B, so the default build is class B. The other classes of the registered inputs (below) are built as separate CUDA build directories with `tools/inputs/npb_materialize_class.sh ft <X>`: it copies `CMakeLists.txt`, `common/` and `cuda/` to `build/ft/cuda-class<X>/src`, replaces `cuda/npbparams.hpp` by `inputs/npbparams.<X>.hpp` (the class-B header with the class-specific defines set from upstream's setparams table), writes `materialize_manifest.json` (sha256 of every copied file) and builds `build/ft/cuda-class<X>/ft_cuda` with the default configuration (`-DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release`); the HIP port has class B only. The "Compile date", "NVCC version", "CUDA version", "CPU device" and "Compile options" lines of the results block print fixed strings of that generated header (`COMPILETIME "31 Aug 2026"`, `CS1`..`CS7`, e.g. `CFLAGS = -O3`), not the date or flags of this build (the uniform Level 1 flag set, [level1/README.md](../README.md)).

**Fix (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** `setup_gpu` (`cuda/impl/default.cu`, `hip/impl/default.cpp`) zeroes `sums_device` right after allocating it: `checksum_gpu_kernel` accumulates the checksums into it with `atomicAdd`, and upstream relied on a fresh allocation reading 0.

**Registered inputs: three size tiers (2026-11-24).** basis `class`: the official classes closest to the 8 / 64 / 192 MiB footprint targets. The default build (class B, 2304 MiB, CTest) is no tier; `default_input` is `class-a`. The class stays a compile-time input (no driver change); niter is part of the class.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `class-s` | s | - | class S: 64x64x64, NITER 6 | 18.0 |
| `class-w` | m | - | class W: 128x128x32, NITER 6 | 36.0 |
| `class-a` | l | - | class A: 256x256x128, NITER 6 | 576.0 |

The rule, the footprint formula and the fixed parameters: `inputs.yaml` (`tiers:`) and [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers".

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cpp` the same). FT has no input data and NPB times all of its operations, the initial conditions included. Before `HPCPERF_ROI_BEGIN_SYNC`: `setup()` (iteration count, header), `setup_gpu_device()` -- the input-independent device count/selection/properties query of NPB's `setup_gpu` -- the poisoned output and `cudaFree(0)` / `hipFree(0)` (device context); inside exactly `impl_run(in, out)`: `setup_gpu` (launch geometry, device allocation, the `sums_device` memset), the index map, the initial conditions and the FFT tables (one after the other, as in upstream's HIP version: upstream's CUDA version ran these three as an OpenMP team, and the uniform Level 1 flags have no OpenMP), the forward FFT, the niter (20 for class B) evolve / inverse FFT / checksum iterations, and the copy-back of the checksums. Nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check (a pending or sticky error of the unchecked allocations, copies or launches exits 1), `impl_release()` (device frees), the per-iteration checksum lines, `verify()` against the class checksums, the results block. Not pure insertions: NPB's untimed start-up pass over the whole problem (`init_ui`, index map, initial conditions, FFT tables, one forward FFT) is removed; the device query moved to `setup_gpu_device()`; the `sums_device` memset (fix above). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 1663 (10 source files, cuda/ + common/: driver `main.cu` + `npbparams.hpp` 424, `common/` 301, `impl/impl.h` 13, `impl/default.cu` 925; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 1961 (11 source files, hip/ + common/: driver `main.cpp` + `npb.hpp` + `npbparams.hpp` 701, `common/` 301 (counted as before, though the HIP build does not compile it), `impl/impl.h` 13, `impl/default.cpp` 946)

## Notes

Upstream's CUDA version runs three set-up steps as an OpenMP team; the uniform Level 1 build has no OpenMP (no OpenMP link, `<omp.h>` removed), so they run one after the other (see "Measurement markers"). ~1.7k LOC (CUDA, 1663; see LOC), under the ~2000 Level 1 size guideline, which counts the CUDA source; the HIP port, 2094 lines before the split, is 1961 now. Recorded per instructions.
