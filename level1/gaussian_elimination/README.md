# Gaussian Elimination

Dense Gaussian elimination solver without pivoting.

## Source

Source suite: Rodinia (cuda/gaussian, data/gaussian)
Upstream repository: https://github.com/HPC-FAIR/rodinia_3.1
Upstream commit: 366b283456506ef2fe2c2b7dc5e83e941ffc5524

## Verified Environment

GCC/G++ 13.3.0 (conda, pinned) | C++20 | CMake 3.28.4 | Ninja 1.13.2 | Python 3.12.3
CUDA Toolkit 13.2 (nvcc 13.2.78, /usr/local/cuda) | NVIDIA B200 (sm_100), driver 595.58.03
HIP/ROCm: source + build config present where noted, unverified (no AMD GPU available)

Reproduce the toolchain from the repository root: `./setup_env.sh` then
`source hpcperf_env.sh` (all user-space versions are pinned in environment.yml).

## Backends

CUDA: working (configure + build + run + validation verified on B200)
HIP: pending (upstream provides no HIP implementation)

## Build

```bash
source hpcperf_env.sh
cmake -S level1/gaussian_elimination -B build/gaussian_elimination/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/gaussian_elimination/cuda
```

## Run

```bash
python3 level1/gaussian_elimination/verify.py ./build/gaussian_elimination/cuda/gaussian_elimination_cuda level1/gaussian_elimination/data/matrix208.txt
```

## Validation

Added check (verify.py): parses the printed solution and verifies the residual ||Ax-b||_inf on the CPU (tol 1e-2 for the float32 solve). Solution print precision raised from %.2f to %.6f for validation.

Run it via:

```bash
ctest --test-dir build/gaussian_elimination/cuda --output-on-failure
```

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/gaussian.cu`, one entry. Before `HPCPERF_ROI_BEGIN_SYNC`: the matrix and right-hand side in host memory (read with `-f`, or generated with `-s`) and `cudaFree(0)` (device context). Inside: the host zeroing of the multiplier matrix (`InitPerRun`), `ForwardSub` (device allocation, uploads, the `Size - 1` Fan1/Fan2 steps with upstream's per-step synchronization and error check, the copy-back of m, a and b) and the host back substitution (`BackSub`, the solution `finalVec`). Excluded inside (`HPCPERF_ROI_EXCLUDE_*`): the device clean-up (`cudaFree`) at the end of `ForwardSub` and the verbose printing of the eliminated matrices m, a and b. After `HPCPERF_ROI_END_SYNC`: a device-error check (a failed allocation, launch or copy exits 1), the printed solution (which `verify.py` checks), upstream's two timer lines, clean-up. Insertions only; a no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 313 (1 source file, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: - (pending)
