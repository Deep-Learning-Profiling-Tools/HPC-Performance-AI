# AO Bench

Ambient-occlusion ray-tracing mini renderer (aobench) producing a PPM image.

## Source

Source suite: HeCBench (src/aobench-cuda, src/aobench-hip)
Upstream repository: https://github.com/ORNL/HeCBench
Upstream commit: 23714d9980070bc5543e99c11fd93ee6f79c6947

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
| `cuda/main.cu` | the **driver** (frozen; with `cuda/impl/`, formerly `cuda/ao.cu`): the arguments (`<iterations> [<width> <height>]`), upstream's scene (`init_scene`: three spheres, a plane) in host memory, the poisoned image buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, a one-line run description and `saveppm` writing `ao.ppm` |
| `cuda/impl/impl.h` | the **interface**: upstream's scene types (`vec`, `Sphere`, `Plane`), `Input {spheres, plane, w, h, nsubsamples, iterations}`, `Output {img}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `ao_bench_cuda`): upstream's device functions, RNG and `render_kernel`, `gpuErrchk`, and `render()` called `iterations` times (each allocates the device image and spheres, uploads the spheres, launches the kernel in blocks of 16 x 16 threads -- upstream's only configuration --, copies the image back and frees) |
| `hip/` | the same layout for HIP (untested: no ROCm) |

All six files keep upstream's CRLF line endings. The image size is a driver argument since 2026-11-24 (the size tiers: `<iterations> <width> <height>`; without it upstream's compile-time `WIDTH` x `HEIGHT` = 256 x 256, so upstream's `./main 100` is unchanged), the sub-sampling (2 x 2) stays a compile-time constant of the driver; both are passed in `Input`. The driver parses the arguments strictly and refuses (message, exit 2) a non-integer, `iterations` < 1 (0 left the poisoned image as the result) and an image with 3 x width x height > INT_MAX (the kernel indexes the image with `int`); a wrong argument count is upstream's usage message (exit 1); `NAO_SAMPLES` (8 x 8 occlusion rays) and `BLOCK_SIZE` stay with the kernel in the implementation. Upstream's chrono timer in `render()`, the two `gpuErrchk( cudaDeviceSynchronize() )` that bounded it and the "Average kernel time" print are gone; a kernel fault is still reported by the checked copy-back that follows the launch, and a launch error (upstream: checked only with `-DDEBUG`) by the driver's device-error check after the ROI. That timer line was the binary's only stdout line, so the driver now prints one run description (`aobench: <iterations> renders of the <width> x <height> scene, ...`); the registry's diagnostic `ppm_written` (regex `^`, rule `present`) needs an output line. The image buffer is allocated by the driver before the ROI (upstream: inside it) and poisoned (all-ones bytes, a white image), so an implementation that does not write it fails the image check. Kernel, device functions and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the image is bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/ao_bench -B build/ao_bench/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/ao_bench/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/ao_bench -B build/ao_bench/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/ao_bench/hip
```

## Run

```bash
./build/ao_bench/cuda/ao_bench_cuda 100              # upstream's run line: 100 renders of the 256 x 256 image
./build/ao_bench/cuda/ao_bench_cuda 1 4736 4736      # size tier m: one render of a 4736 x 4736 image
```

## Registered inputs (size tiers, 2026-11-24)

Three size tiers of one task (tools/inputs/README.md "Size tiers"): square images (upstream's aspect), each side a multiple of the 16 x 16 thread block; `iterations` is 1 in every tier (each render recomputes the same image of the same scene: a pure repetition). The former input `iter100` (upstream's `./main 100`) is no longer registered; it stays the ctest command.

| id | tier | params | footprint MiB |
|---|---|---|---|
| `w1664-h1664-iter1` (default) | s | 1664 x 1664, iterations 1, nsubsamples 2 | 7.9 |
| `w4736-h4736-iter1` | m | 4736 x 4736, iterations 1, nsubsamples 2 | 64.2 |
| `w8192-h8192-iter1` | l | 8192 x 8192, iterations 1, nsubsamples 2 | 192.0 |

Footprint = 3 x width x height (the RGB image) + 48 bytes (the three spheres). The registry's `check:` compares `ao.ppm` with the frozen hash of the 256 x 256 `iter100` image only; the tiers have no reference image yet.

## Validation

Added sanity check (verify.py): PPM structure, non-degenerate image, and byte-identical output across two runs (deterministic per-pixel RNG). Upstream ships no reference. Since 2026-10-27 the ctest also requires the image to be byte-identical to the frozen B200 reference image of the input (`verify.py --reference reference/iter100.sha256`, i.e. `check_ppm.py`, the registry's check): the sanity checks alone accept a wrong but deterministic, non-constant image. Since 2026-11-24 `verify.py` deletes any existing `ao.ppm` before each run and fails when the run exits 0 without writing a new one, so a stale image from an earlier run is never checked.

Run it via:

```bash
ctest --test-dir build/ao_bench/cuda --output-on-failure
```

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the scene (`init_scene`, three spheres and a plane), the poisoned host image buffer and `cudaFree(0)` (`hipFree(0)`) so the device context is created outside; inside exactly `impl_run(in, out)` -- the `iterations` calls of upstream's `render()`, each of which allocates the device image and spheres, uploads the spheres, launches the render kernel, copies the image back and frees; nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: a device-error check (exit 1), `impl_release()` (nothing left to free), the run description and `saveppm` writing `ao.ppm` (checked outside the binary) -- skipped in a measurement run (`HPCPERF_SKIP_OUTPUT=1`, set by tools/timing and `hpcperf_inputs.py measure`; the file lies outside the ROI and only lengthened the run; ctest and the checks never set it). The allocations, copies and frees inside `render()` are checked by upstream's own `gpuErrchk` (non-zero exit). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 379 (3 source files, cuda/ + common/: driver `main.cu` 93, `impl/impl.h` 31, `impl/default.cu` 255; non-blank non-comment lines, recounted 2026-11-24 after the image-size arguments -- method in level1/README.md)
HIP: 379 (3 source files, hip/ + common/; same split)
