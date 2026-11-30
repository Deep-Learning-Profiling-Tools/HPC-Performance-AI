# NPB MG

NAS Parallel Benchmarks MultiGrid: V-cycle Poisson solver on a 3D grid (CLASS=B).

## Source

Source suite: NPB-GPU (CUDA/MG/mg.cu, HIP/MG/mg.cpp)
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
| `cuda/main.cu` | the **driver** (frozen; with `cuda/impl/`, formerly `cuda/mg.cu`): the class detection, the coefficients a and c, NPB's untimed input set-up in host memory (`setup`: the multilevel grid; `zero3`: the zero initial approximation u; `zran3` with `bubble`, `power` and the host `comm3`: the right-hand side v), the header, `setup_gpu_device()` (device count, selection, properties), the poisoned output, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the verification of the L2 norm against the class value (relative error <= 1e-8) and NPB's results block (`c_print_results`); `common/` and `cuda/npbparams.hpp` are the driver's |
| `cuda/impl/impl.h` | the **interface**: the class from `npbparams.hpp`, the array sizes `NM`, `NV`, `NR`, `MAXLEVEL`, `Input {u, v, a, c, nx, ny, nz, m1, m2, m3, ir, lt, lb, n1, n2, n3, nit, max_threads_per_block, warp_size}` (u in NPB's multilevel layout -- level k at offset ir[k] -- with the finest level zero, v the right-hand side on the finest level, the two coefficient sets, the level geometry of NPB's `setup`, the number of V-cycles and the two device limits the driver queried before the ROI), `Output {rnm2}` (the L2 norm of the final residual), `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `mg_cuda`): `setup_gpu` (launch configuration, allocation, the uploads of a, c, u and v), the initial residual and its norm, the nit V-cycles (`mg3P_gpu` + `resid_gpu`) and the final `norm2u3_gpu` with its host reduction |
| `hip/main.cpp`, `hip/impl/` | the same layout for HIP (untested: no ROCm; `hip/npb.hpp` is the driver's) |

Removed with the split: NPB's own timer (`timer_clear/start/stop/read`, from after `setup_gpu` to the final norm; the results block now prints `Time in seconds = 0.00` and `Mop/s total = 0.00` -- the measured time is the ROI) and upstream's per-kernel `PROFILING` timers and table, with the CMake option `HPCPERF_NPB_PROFILING` (this benchmark no longer has it); the unused host V-cycle `mg3P` and the host routines only it reached (`interp`, `psinv`, `resid`, `rprj3`, `norm2u3`, `rep_nrm`, `showall`; the start-up iteration that called it was already removed under the Level 1 rule, and the pre-split build warned #177 about `mg3P`). The host residual array r and its upload are removed as dead work (2026-11-29, the user's decision): nothing writes r on the host, and the device r is written by `resid_gpu` / `rprj3_gpu` (each followed by `comm3`) before it is read; the upload was 157.6 MB, 10.5 of the 60.9 ms ROI at class B, and upstream did it outside NPB's timer. The NPB parameter table (`GPU Kernel / Threads Per Block`) prints `npbparams.hpp`'s `MG_THREADS_PER_BLOCK_ON_*`, the launch configuration the implementation starts from (upstream's `setup_gpu` falls back to the warp size above the device maximum, never on a current GPU; the interp, psinv, resid and rprj3 launches adapt it to the level's dimensions, as upstream's do). Kernels, launch configuration and the order of the device and host steps are upstream's; all 9 kernels' SASS is identical to the pre-split build's (cuobjdump of both B200 builds, class B and the class builds A, C and D, 2026-11-24), the kernels use no atomics and the host reduction of `norm2u3_gpu` is the same IEEE double-precision source in the same order, so rnm2 is bit-identical by construction (not re-run: no GPU was used for the split). The class builds (`tools/inputs/npb_materialize_class.sh mg S|W`) copy `cuda/` with `cuda/impl/` and build the same two files.

## Build

```bash
source hpcperf_env.sh
cmake -S level1/mg -B build/mg/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/mg/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/mg -B build/mg/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/mg/hip
```

## Run

```bash
./build/mg/cuda/mg_cuda
```

## Validation

Built-in NPB verification (reference L2 norm for the problem class); prints 'Verification = SUCCESSFUL'.

Run it via:

```bash
ctest --test-dir build/mg/cuda --output-on-failure
```

**Problem class.** The class is fixed at compile time: `cuda/npbparams.hpp` (and `hip/npbparams.hpp`) is the header upstream's `sys/setparams` generated for CLASS=B, so the default build is class B. The other classes of the registered inputs (below) are built as separate CUDA build directories with `tools/inputs/npb_materialize_class.sh mg <X>`: it copies `CMakeLists.txt`, `common/` and `cuda/` to `build/mg/cuda-class<X>/src`, replaces `cuda/npbparams.hpp` by `inputs/npbparams.<X>.hpp` (the class-B header with the class-specific defines set from upstream's setparams table), writes `materialize_manifest.json` (sha256 of every copied file) and builds `build/mg/cuda-class<X>/mg_cuda` with the default configuration (`-DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release`); the HIP port has class B only. The "Compile date", "NVCC version", "CUDA version", "CPU device" and "Compile options" lines of the results block print fixed strings of that generated header (`COMPILETIME "31 Aug 2026"`, `CS1`..`CS7`, e.g. `CFLAGS = -O3`), not the date or flags of this build (the uniform Level 1 flag set, [level1/README.md](../README.md)).

**Registered inputs: three size tiers (2026-11-24).** basis `class`: the official classes closest to the 8 / 64 / 192 MiB footprint targets; A has the same grid and footprint as B (NIT 4), the tie went to upstream's default class B. The class stays a compile-time input (no driver change); niter is part of the class.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `class-s` | s | - | class S: 32^3, NIT 4 | 1.0 |
| `class-w` | m | - | class W: 128^3, NIT 4 | 55.6 |
| `class-b` | l | - | class B: 256^3, NIT 20 (the default build) | 432.7 |

The rule, the footprint formula and the fixed parameters: `inputs.yaml` (`tiers:`) and [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers".

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cpp` the same): before `HPCPERF_ROI_BEGIN_SYNC` `setup`, the zeroed solution `u` and the right-hand side `v` generated on the host (`zero3`, `zran3`, untimed in NPB), the header, `setup_gpu_device()` -- the input-independent device count/selection/properties query of NPB's `setup_gpu` -- the poisoned output and `cudaFree(0)` / `hipFree(0)` (device context); inside exactly `impl_run(in, out)`: `setup_gpu` (launch geometry, device allocation, upload of a, c, u, v), the initial residual and its norm, the nit V-cycles (20 for class B; `mg3P_gpu` + `resid_gpu`), and the final residual norm `norm2u3_gpu`, which returns rnm2 to the host (NPB's own timer started only after `setup_gpu`). Nothing is excluded. After `HPCPERF_ROI_END_SYNC`: a device-error check (a pending or sticky error of the unchecked allocations, copies or launches exits 1), `impl_release()` (device frees), the verification of rnm2 against the class L2 norm (relative error <= 1e-8), the results block. Not pure insertions: NPB's untimed start-up sequence (host norms, `resid` and one host `mg3P` iteration) is removed, and with it upstream's second `setup` / `zero3` / `zran3`, which only re-initialized u and v after that sequence (setup is idempotent, zran3 deterministic); the device query moved to `setup_gpu_device()`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 1816 (10 source files, cuda/ + common/: driver `main.cu` + `npbparams.hpp` 658, `common/` 301, `impl/impl.h` 27, `impl/default.cu` 830; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 2095 (11 source files, hip/ + common/: driver `main.cpp` + `npb.hpp` + `npbparams.hpp` 938, `common/` 301 (counted as before, though the HIP build does not compile it), `impl/impl.h` 27, `impl/default.cpp` 829)

## Notes

Flagged Borderline Level 1 as a single file (CUDA 2221 / HIP 2512 LOC before the split). The split dropped the unused host V-cycle (`mg3P` and the host routines only it reached), so the CUDA source is now ~1.8k LOC (1816; HIP 2095; see LOC), under the ~2000 guideline, which counts the CUDA source; the `Borderline Level 1` flag of the level1/README.md catalog predates this count. Recorded per instructions.
