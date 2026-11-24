# NPB IS

NAS Parallel Benchmarks Integer Sort: bucketed integer key ranking (CLASS=B).

## Source

Source suite: NPB-GPU (CUDA/IS/is.cu, HIP/IS/is.cpp)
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
cmake -S level1/is -B build/is/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/is/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/is -B build/is/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/is/hip
```

## Run

```bash
./build/is/cuda/is_cuda
```

## Validation

Built-in NPB verification (partial and full key ranking checks); prints 'Verification = SUCCESSFUL'.

Run it via:

```bash
ctest --test-dir build/is/cuda --output-on-failure
```

**Problem class.** The class is fixed at compile time: `cuda/npbparams.hpp` (and `hip/npbparams.hpp`) is the header upstream's `sys/setparams` generated for CLASS=B, so the default build is class B. Classes A and C (the registered inputs `class-a`, `class-c`) are built as separate CUDA build directories with `tools/inputs/npb_materialize_class.sh is <A|C>`: it copies `CMakeLists.txt`, `common/` and `cuda/` to `build/is/cuda-class<X>/src`, replaces `cuda/npbparams.hpp` by `inputs/npbparams.<X>.hpp` (the class-B header with the class-specific defines set from upstream's setparams table), writes `materialize_manifest.json` (sha256 of every copied file) and builds `build/is/cuda-class<X>/is_cuda` with the default configuration (`-DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release`); the HIP port has class B only. The "Compile date", "NVCC version", "CUDA version", "CPU device" and "Compile options" lines of the results block print fixed strings of that generated header (`COMPILETIME "31 Aug 2026"`, `CS1`..`CS7`, e.g. `CFLAGS = -O3`), not the date or flags of this build (the uniform Level 1 flag set, [level1/README.md](../README.md)).

**Measurement markers.** The region of interest `tools/timing` measures is marked with `hpcperf_roi.h` in `cuda/is.cu`, identically in `hip/is.cpp`. Before `HPCPERF_ROI_BEGIN_SYNC`: the class's partial-verification tables, the header, `setup_gpu_device()` -- the input-independent device count/selection/properties query of NPB's `setup_gpu`, moved there unchanged -- and `cudaFree(0)` / `hipFree(0)` (device context). Inside: `setup_gpu` (launch geometry, device allocation, upload of the test-index table), the key generation `create_seq_gpu` on the device -- input provision, untimed in NPB, excluded (`HPCPERF_ROI_EXCLUDE_*`; it follows the device set-up) --, the upload of the zeroed partial-verification counter, the MAX_ITERATIONS (10) ranking iterations `rank_gpu`, each ending with NPB's partial verification as a device kernel (`rank_gpu_kernel_7`, counting into `passed_verification_device`), and the copy-back of that count. Also excluded: the iteration report (header and per-iteration line; the ranking launches keep running on the device). **Documented exception to the Level 1 rule:** the ranking result (the key ranks) stays on the device and the ROI ends at NPB's partial-verification count -- NPB's own definition of the timed part --, and that check runs inside the timed kernels (`verify_vs_roi = inside` in `tools/timing/cases/level1_apps.tsv`; inseparable without editing an upstream kernel). After `HPCPERF_ROI_END_SYNC`: a device-error check (a pending or sticky error of the unchecked allocations, copies or launches exits 1), `full_verify_gpu` (the sort check of the last ranking on the device, untimed in NPB) with its own device-error check (exit 1), the verdict (`passed_verification` must equal 5 x MAX_ITERATIONS + 1), the results block, clean-up. Not pure insertions: NPB's untimed start-up ranking iteration (`rank_gpu(1)`) is removed; the device query moved to `setup_gpu_device()`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 1294 (8 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 1571 (9 source files, hip/ + common/)
