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

**Problem class.** The class is fixed at compile time: `cuda/npbparams.hpp` (and `hip/npbparams.hpp`) is the header upstream's `sys/setparams` generated for CLASS=B, so the default build is class B. Classes A, C and D (the registered inputs `class-a`, `class-c`, `class-d`) are built as separate CUDA build directories with `tools/inputs/npb_materialize_class.sh mg <A|C|D>`: it copies `CMakeLists.txt`, `common/` and `cuda/` to `build/mg/cuda-class<X>/src`, replaces `cuda/npbparams.hpp` by `inputs/npbparams.<X>.hpp` (the class-B header with the class-specific defines set from upstream's setparams table), writes `materialize_manifest.json` (sha256 of every copied file) and builds `build/mg/cuda-class<X>/mg_cuda` with the default configuration (`-DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release`); the HIP port has class B only. The "Compile date", "NVCC version", "CUDA version", "CPU device" and "Compile options" lines of the results block print fixed strings of that generated header (`COMPILETIME "31 Aug 2026"`, `CS1`..`CS7`, e.g. `CFLAGS = -O3`), not the date or flags of this build (the uniform Level 1 flag set, [level1/README.md](../README.md)).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/mg.cu`, identically in `hip/mg.cpp`. Before `HPCPERF_ROI_BEGIN_SYNC`: `setup`, the zeroed solution `u` and the right-hand side `v` generated on the host (`zero3`, `zran3`, untimed in NPB), the header, `setup_gpu_device()` -- the input-independent device count/selection/properties query of NPB's `setup_gpu`, moved there unchanged -- and `cudaFree(0)` / `hipFree(0)` (device context). Inside: `setup_gpu` (launch geometry, device allocation, upload of a, c, u, v, r), the initial residual and its norm, the nit V-cycles (20 for class B; `mg3P_gpu` + `resid_gpu`), and the final residual norm `norm2u3_gpu`, which returns rnm2 to the host (NPB's own timer starts only after `setup_gpu`). No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a pending or sticky error of the unchecked allocations, copies or launches exits 1), the verification of rnm2 against the class L2 norm (relative error <= 1e-8), the results block, clean-up. Not pure insertions: NPB's untimed start-up sequence (host norms, `resid` and one host `mg3P` iteration) is removed, and with it upstream's second `setup` / `zero3` / `zran3`, which only re-initialized u and v after that sequence (setup is idempotent, zran3 deterministic); the device query moved to `setup_gpu_device()`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 2221 (8 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 2512 (9 source files, hip/ + common/)

## Notes

Borderline Level 1: standalone CUDA source is ~2.2k LOC (2221; HIP 2512; see LOC), above the ~2000 guideline. Flagged for review, not removed.
