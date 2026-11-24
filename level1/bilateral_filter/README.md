# Bilateral Filter

Edge-preserving bilateral filter over a synthetic image.

## Source

Source suite: HeCBench (src/bilateral-cuda, src/bilateral-hip)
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
| `cuda/main.cu` | the **driver** (frozen): the arguments, the image (`srand(123)`, `rand() % 256`) in host memory, the poisoned result buffers, `cudaFree(0)`, the ROI around the calls `impl_run(in, 3, out_r3)`, `impl_run(in, 6, out_r6)`, `impl_run(in, 9, out_r9)` of the selected radii (sixth argument; default all three), the device-error check, `impl_release()`, then per radius the golden capture and the CPU reference `reference<R>` with upstream's per-pixel comparison (`HPCPERF_CPU_REFERENCE=1` only), and the PASS/FAIL/SKIP_VERIFY print |
| `cuda/impl/impl.h` | the **interface**: `Input {src, w, h, a_square, variance_I, variance_spatial, repeat}`, `Output {dst}`, `impl_run(in, radius, out)`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `bilateral_filter_cuda`): the kernel `bilateralFilter<R>`; the first call allocates the two device images and uploads the input (upstream's shared set-up), every call runs the `repeat` launches of its radius (blocks of 16 x 16 threads, upstream's only launch configuration) and copies the filtered image back |
| `hip/` | the same layout for HIP (untested: no ROCm) |

Without a sixth argument the three radii stay one task, processed in one run, as upstream; they are problem parameters of the benchmark, not versions. The optional sixth argument `<radius>` (3, 6 or 9; driver change 2026-11-24, the radius is the size tiers' problem parameter) filters with that radius only (its result buffer, its `impl_run` call, its golden capture, its CPU reference); another radius, and an image of more than INT_MAX pixels, is refused (exit 2). The driver now generates the image before the ROI (upstream: after the device allocation, an excluded part of the first ROI entry) and keeps the three filtered images in separate host buffers (upstream reused one), poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison; host memory at the largest registered input (the l tiers, 7104x3456, one radius): the image, one result and the CPU reference's buffer, 3 x 98 MB. With the split upstream's chrono timer per radius (with the two `cudaDeviceSynchronize` calls that only served it) and its "Average kernel execution time (RxR)" prints are gone. The kernel and the order of the device calls are upstream's; the kernel's SASS (`bilateralFilter<3>`, `<6>`, `<9>`) is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the images are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/bilateral_filter -B build/bilateral_filter/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/bilateral_filter/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/bilateral_filter -B build/bilateral_filter/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/bilateral_filter/hip
```

## Run

```bash
./build/bilateral_filter/cuda/bilateral_filter_cuda 2960 1440 0.5 0.5 1000      # upstream: radii 3, 6, 9
./build/bilateral_filter/cuda/bilateral_filter_cuda 4144 2016 0.5 0.5 1 3       # one radius (size tier r3 m)
```

## Inputs (size tiers)

The registered performance inputs are three size tiers s / m / l per filter radius (tier group); rule, caps and schema:
[tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers". Footprint = 2 x width x height x 4 B (`d_src`,
`d_dst`), the same for every radius; `repeat` 1 (each launch recomputes the same image), intensity / spatial 0.5
(upstream run line), upstream's 37:18 aspect.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `r3-w1480-h720-rep1` | s | r3 | 1480x720, radius 3, intensity 0.5, spatial 0.5, repeat 1 | 8.13 |
| `r3-w4144-h2016-rep1` | m | r3 | 4144x2016, radius 3, intensity 0.5, spatial 0.5, repeat 1 | 63.74 |
| `r3-w7104-h3456-rep1` | l | r3 | 7104x3456, radius 3, intensity 0.5, spatial 0.5, repeat 1 | 187.31 |
| `r6-w1480-h720-rep1` | s | r6 | 1480x720, radius 6, intensity 0.5, spatial 0.5, repeat 1 | 8.13 |
| `r6-w4144-h2016-rep1` | m | r6 | 4144x2016, radius 6, intensity 0.5, spatial 0.5, repeat 1 | 63.74 |
| `r6-w7104-h3456-rep1` | l | r6 | 7104x3456, radius 6, intensity 0.5, spatial 0.5, repeat 1 | 187.31 |
| `r9-w1480-h720-rep1` | s | r9 | 1480x720, radius 9, intensity 0.5, spatial 0.5, repeat 1 | 8.13 |
| `r9-w4144-h2016-rep1` | m | r9 | 4144x2016, radius 9, intensity 0.5, spatial 0.5, repeat 1 | 63.74 |
| `r9-w7104-h3456-rep1` | l | r9 | 7104x3456, radius 9, intensity 0.5, spatial 0.5, repeat 1 | 187.31 |

`default_input`: `r3-w4144-h2016-rep1`. The earlier inputs `w2960-h1440` (upstream's run line) and `w5920-h2880` (all three
radii, `repeat` 1000) were replaced by the tiers on 2026-11-24; their frozen references stay in `reference/`.

## Validation

Golden reference (tools/golden): a plain run captures the 3x3, 6x6 and 9x9 filtered images (`dst.r3/r6/r9`; max |a - g| <= 1e-3 minus the golden's own deviation from the CPU reference), and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`; since 2026-11-24 the size tier `r3-w4144-h2016-rep1`, which has no frozen reference yet -- the references in `reference/` belong to the replaced inputs). The upstream CPU reference (`reference<R>` from `common/reference.h`, |cpu - gpu| <= 1e-3 per pixel) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/bilateral_filter/cuda --output-on-failure
```


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the arguments, the image generated in host memory (`srand(123)`), the poisoned result buffers and `cudaFree(0)` (`hipFree(0)`); inside exactly the calls `impl_run(in, 3, ...)`, `impl_run(in, 6, ...)`, `impl_run(in, 9, ...)` of the selected radii (sixth argument, as every size tier: that one; without it all three, 2026-11-24) -- the two device allocations and the image upload (first call), per radius the `repeat` launches and the copy-back of its filtered image; after `HPCPERF_ROI_END_SYNC` a device-error check (exit 1; the implementation's device calls are unchecked, as upstream's), `impl_release()` (device frees), then per radius the golden capture and the comparison with `reference<R>` (`HPCPERF_CPU_REFERENCE=1` only), and the final PASS/FAIL/SKIP_VERIFY print. Nothing is excluded. Before the split the ROI had four entries in one process (the shared set-up with the image generation excluded, then one per radius with upstream's timer and print); now one entry per run. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 234 (4 source files, cuda/ + common/: driver `main.cu` 98, `common/reference.h` 39, `impl/impl.h` 17, `impl/default.cu` 80; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 234 (4 source files, hip/ + common/; same split)
