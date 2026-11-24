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

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `cuda/gaussian.cu` | the **driver** (frozen; with `cuda/impl/`): the arguments, the system read from the file (`-f`, `InitProblemOnce`) or generated (`-s`, `create_matrix`, b = 1) in host memory, the multiplier matrix's allocation, the result buffers (eliminated matrix and right-hand side, solution; separate from the input: upstream eliminated `a` and `b` in place), `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the printed matrices m, a, b (unless `-q`) and the printed solution |
| `cuda/impl/impl.h` | the **interface**: `Input {a, b, Size}`, `Output {m, a, b, x}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `gaussian_elimination_cuda`): `InitPerRun` (zeroing m), the kernels `Fan1` / `Fan2`, `ForwardSub` (`MAXBLOCKSIZE` = 512 threads for Fan1, 4 x 4 for Fan2: upstream's only launch configuration; per-step synchronization and `checkCUDAError`), the copy-back of m, a and b, the host back substitution `BackSub` into the solution; `impl_release` frees the device buffers |

Removed with the split: upstream's two `gettimeofday` timers and their lines (`Time total (including memory transfers)`, `Time for CUDA kernels`) and the `WG size of kernel 1 = ..., WG size of kernel 2= ...` line (the implementation's launch configuration). The device frees at the end of `ForwardSub` (formerly excluded from the ROI) moved to `impl_release`, after the ROI, and the printing of the eliminated matrices (formerly excluded too) to the driver, after the ROI: the ROI has no excludes now. The program's stdout is otherwise unchanged (the same matrices and solution in the same order). Kernels, host code and the order of the device calls are upstream's; the SASS of both kernels is identical to the pre-split build's and so is the floating-point instruction sequence of `BackSub` (cuobjdump / objdump of both B200 builds, 2026-11-24), so the solution is unchanged by construction (not re-run: no GPU was used for the split).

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

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/gaussian.cu`: before `HPCPERF_ROI_BEGIN_SYNC` the matrix and right-hand side in host memory (read with `-f`, or generated with `-s`), the result buffers (eliminated a and b and the solution poisoned; the multiplier matrix is zeroed inside, as upstream) and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the host zeroing of the multiplier matrix (`InitPerRun`), `ForwardSub` (device allocation, uploads, the `Size - 1` Fan1/Fan2 steps with upstream's per-step synchronization and error check, the copy-back of m, a and b) and the host back substitution (`BackSub`, the solution). No excludes (2026-11-24; before the split the device clean-up and the verbose printing were excluded inside). After `HPCPERF_ROI_END_SYNC`: a device-error check (a failed allocation, launch or copy exits 1), `impl_release()` (the device frees), the verbose printing of m, a and b, the printed solution (which `verify.py` checks), clean-up. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 344 (3 source files, cuda/ + common/: driver `gaussian.cu` 202, `impl/impl.h` 16, `impl/default.cu` 126; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: - (pending)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: n
- fixed: none
- footprint: footprint = 2 x 4 B x n^2 + 4 B x n (m, a, b)
- default input: `s1024`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `s1024` | s | n 1024 | 8.0 |
| `s2896` | m | n 2896 | 64.0 |
| `s5024` | l | n 5024 | 192.6 |
