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

**Problem class.** The class is fixed at compile time: `cuda/npbparams.hpp` (and `hip/npbparams.hpp`) is the header upstream's `sys/setparams` generated for CLASS=B, so the default build is class B. Classes A and C (the registered inputs `class-a`, `class-c`) are built as separate CUDA build directories with `tools/inputs/npb_materialize_class.sh ep <A|C>`: it copies `CMakeLists.txt`, `common/` and `cuda/` to `build/ep/cuda-class<X>/src`, replaces `cuda/npbparams.hpp` by `inputs/npbparams.<X>.hpp` (the class-B header with the class-specific defines set from upstream's setparams table), writes `materialize_manifest.json` (sha256 of every copied file) and builds `build/ep/cuda-class<X>/ep_cuda` with the default configuration (`-DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release`); the HIP port has class B only. The "Compile date", "NVCC version", "CUDA version", "CPU device" and "Compile options" lines of the results block print fixed strings of that generated header (`COMPILETIME "31 Aug 2026"`, `CS1`..`CS7`, e.g. `CFLAGS = -O3`), not the date or flags of this build (the uniform Level 1 flag set, [level1/README.md](../README.md)).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/ep.cu`, identically in `hip/ep.cpp`. EP has no input data. Before `HPCPERF_ROI_BEGIN_SYNC`: `setup_gpu_device()` -- the input-independent device count/selection/properties query of NPB's `setup_gpu`, moved there unchanged -- and `cudaFree(0)` / `hipFree(0)` (device context). Inside: the multiplier (host `randlc`), `setup_gpu` (launch geometry, device allocation), the one kernel launch, the copy-back of the per-block partial sums (q, sx, sy) and their reduction on the host; the ROI ends with sx, sy and the counts on the host (NPB's own timer covers the kernel only). No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a pending or sticky error of the unchecked allocations, copies or launches exits 1), the verification of sx and sy against the class values, the results block, clean-up. Not pure insertions: the device query moved to `setup_gpu_device()`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 756 (8 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 1033 (9 source files, hip/ + common/)
