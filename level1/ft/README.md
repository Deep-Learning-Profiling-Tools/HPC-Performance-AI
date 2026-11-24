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

**Problem class.** The class is fixed at compile time: `cuda/npbparams.hpp` (and `hip/npbparams.hpp`) is the header upstream's `sys/setparams` generated for CLASS=B, so the default build is class B. Classes A and C (the registered inputs `class-a`, `class-c`) are built as separate CUDA build directories with `tools/inputs/npb_materialize_class.sh ft <A|C>`: it copies `CMakeLists.txt`, `common/` and `cuda/` to `build/ft/cuda-class<X>/src`, replaces `cuda/npbparams.hpp` by `inputs/npbparams.<X>.hpp` (the class-B header with the class-specific defines set from upstream's setparams table), writes `materialize_manifest.json` (sha256 of every copied file) and builds `build/ft/cuda-class<X>/ft_cuda` with the default configuration (`-DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release`); the HIP port has class B only. The "Compile date", "NVCC version", "CUDA version", "CPU device" and "Compile options" lines of the results block print fixed strings of that generated header (`COMPILETIME "31 Aug 2026"`, `CS1`..`CS7`, e.g. `CFLAGS = -O3`), not the date or flags of this build (the uniform Level 1 flag set, [level1/README.md](../README.md)).

**Fix (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** `setup_gpu` zeroes `sums_device` right after allocating it: `checksum_gpu_kernel` accumulates the checksums into it with `atomicAdd`, and upstream relied on a fresh allocation reading 0.

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/ft.cu`, identically in `hip/ft.cpp`. FT has no input data and NPB times all of its operations, the initial conditions included. Before `HPCPERF_ROI_BEGIN_SYNC`: `setup()` (iteration count, header), `setup_gpu_device()` -- the input-independent device count/selection/properties query of NPB's `setup_gpu`, moved there unchanged -- and `cudaFree(0)` / `hipFree(0)` (device context). Inside: `setup_gpu` (launch geometry, device allocation, the `sums_device` memset), the index map, the initial conditions and the FFT tables (one after the other, as in upstream's HIP version: upstream's CUDA version ran these three as an OpenMP team, and the uniform Level 1 flags have no OpenMP), the forward FFT, the niter (20 for class B) evolve / inverse FFT / checksum iterations, and the copy-back of the checksums. No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a pending or sticky error of the unchecked allocations, copies or launches exits 1), the per-iteration checksum lines, `verify()` against the class checksums, the results block (NPB's own timer runs from after `setup_gpu` to after `verify()`), clean-up. Not pure insertions: NPB's untimed start-up pass over the whole problem (`init_ui`, index map, initial conditions, FFT tables, one forward FFT) is removed; the device query moved to `setup_gpu_device()`; the `sums_device` memset (fix above). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 1817 (8 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 2094 (9 source files, hip/ + common/)

## Notes

Upstream's CUDA version runs three set-up steps as an OpenMP team; the uniform Level 1 build has no OpenMP (no OpenMP link, `<omp.h>` removed), so they run one after the other (see "Measurement markers"). ~1.8k LOC (CUDA, 1817; see LOC), close to the ~2000 Level 1 size guideline, which counts the CUDA source; the HIP port is 2094 lines. Recorded per instructions.
