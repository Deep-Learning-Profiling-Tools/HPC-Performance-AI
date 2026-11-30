# Background Subtraction

Video background-extraction kernel over synthetic frames.

## Source

Source suite: HeCBench (src/background-subtract-cuda, src/background-subtract-hip)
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

## Structure: frozen driver + one implementation per version (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cu` | the **driver** (frozen): the arguments (`<width> <height> <repeat>`), the initial background (`mt19937(123)`, uniform 0..255) and threshold (128) and all `repeat` frames (the same generator, in frame order) in host memory, the poisoned result buffers, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `Tn` and `Bn`, the CPU reference (`merge_ref` over the stored frames, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {frames, Bn0, Tn0, imgSize, repeat}`, `Output {Tn, Bn}`, `impl_run`, `impl_release`, `impl_version` (printed); it states upstream's frame history (for frame i >= 2: `Img` = frame i-2, `Img1` = frame i, `Img2` = frame i-1) |
| `cuda/impl/<version>.cu` | one **implementation** per version: the six device allocations, the uploads of the initial state, per frame the upload and the rotation of the three device frame buffers, from frame 2 on the version's kernels, blocks of 256 threads (upstream's only launch configuration), the copy-back of `Tn` and `Bn` |
| `hip/` | the same layout for HIP (untested: no ROCm) |

| version (`inputs.yaml` `versions:`) | executable | kernels per frame (frame >= 2) | upstream |
|---|---|---|---|
| `split` | `background_subtraction_split_cuda` | `findMovingPixels` (moving-pixel map `Mp`) + `updateBackground` + `updateThreshold` | `<merge>` = 0 |
| `merged` | `background_subtraction_merged_cuda` | the fused kernel `merge` | `<merge>` = 1 |

Versions (owner decision, 2026-11-24): upstream's third argument `<merge>` chose at run time between its two implementations of the same task (same frames, same `Tn` and `Bn`); they are two versions now, `cuda/impl/split.cu` and `cuda/impl/merged.cu` (until then the two branches of `cuda/impl/default.cu`, removed), one executable each (the version is chosen only by which implementation is linked; the uniform Level 1 flags, no definitions). Each file holds upstream's kernels of its path unchanged and upstream's device calls in upstream's order; `merged` keeps upstream's allocation of the moving-pixel map `Mp`, which its kernel never touches, so the two versions differ only in their kernels (and have the same device footprint). The driver's arguments are `<width> <height> <repeat>`; upstream's four-argument form is a usage error (exit 1, as upstream's), never reinterpreted. The driver parses them strictly and refuses (message, exit 2) a non-integer, width or height < 1, repeat < 0 and a frame with width x height > INT_MAX - 255 (the pixel count is an `int`, and so is the grid computation `(imgSize + 255) / 256`); it prints one description line `<version>: <repeat> frames of <width> x <height> pixels`.

All frames are generated before the ROI into one host buffer of `repeat` x width x height bytes (0.86 GB for the default input `w4096-h2048-r102`, 3.4 GB for the size tier l `w8192-h4096-r102`); generator and order are upstream's (the initial background first, then frame 0, 1, ...), so every frame is byte-identical to the one upstream drew inside its frame loop. The CPU reference runs after the ROI over the stored frames, on the same frame triples (upstream: interleaved with the frame loop). With the split upstream's chrono timer around each frame's kernels, the `cudaDeviceSynchronize` that only served it and the "Average kernel execution time" print are gone; the driver keeps the result in buffers separate from the initial state and poisons them (all-ones bytes) before the ROI. Kernels and the order of the device calls are upstream's; the kernels' SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so `Tn` and `Bn` are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/background_subtraction -B build/background_subtraction/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/background_subtraction/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/background_subtraction -B build/background_subtraction/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/background_subtraction/hip
```

## Run

```bash
./build/background_subtraction/cuda/background_subtraction_split_cuda 4096 2048 102    # upstream's ./main 4096 2048 0 102
./build/background_subtraction/cuda/background_subtraction_merged_cuda 4096 2048 102   # upstream's ./main 4096 2048 1 102
```

## Validation

Golden reference (tools/golden): a plain run captures the final `Tn` and `Bn` images (unsigned char, compared exactly), and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). The frozen references belong to the former inputs (`w4096-h2048-merged0-r102`, ...); the size tiers have none yet, and the per-version golden check is not wired (the golden tools have no version support). ctest runs one smoke test per version on upstream's 4096 x 2048 frames and 102 frames (`background_subtraction_<version>_run`, exit 0 required; a device error exits 1); until 2026-11-24 it ran `hpcperf_golden.py run` on the registry's default input. The upstream CPU reference (`merge_ref` on every frame, max error must be 0) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/background_subtraction/cuda --output-on-failure
```

## Registered inputs (size tiers, 2026-11-24)

Three size tiers of one task (tools/inputs/README.md "Size tiers"; every version runs every tier): frames with upstream's 2:1 aspect, m is upstream's own 4096 x 2048 frame (anchor); `repeat` is upstream's 102 frames in every tier (frames are the task: each frame updates the background and threshold the next one reads).

| id | tier | params | footprint MiB |
|---|---|---|---|
| `w1664-h832-r102` | s | 1664 x 832, repeat 102, seed 123 | 7.9 |
| `w4096-h2048-r102` (default) | m | 4096 x 2048, repeat 102, seed 123 | 48.0 |
| `w8192-h4096-r102` | l | 8192 x 4096, repeat 102, seed 123 | 192.0 |

Footprint = 6 x width x height bytes (three frame buffers, `Bn`, `Mp`, `Tn`). Until 2026-11-24 four hand-picked inputs were registered (`w4096-h2048-merged0-r102`, `w4096-h2048-merged1-r102`, `w8192-h4096-merged0-r102`, `w4096-h2048-merged0-r1002`, timed with upstream's kernel-only "Average kernel execution time"); their pilot calibration of 2026-09-21 is under `HPC-Performance-AI-results/inputs-pilot-2026-09-21/measurements/level1-background_subtraction/`. The timer is the ROI (`inputs.yaml` `timing: kind: roi`; see "Measurement markers"). The binary exits 0 whatever the numerical result (only a device error exits 1), so the exit code alone says nothing about correctness.

**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the arguments, the initial background/threshold and all frames generated in host memory, the poisoned result buffers and `cudaFree(0)` (`hipFree(0)`); inside exactly `impl_run(in, out)` -- the six device allocations, the uploads of the initial `Bn` and `Tn`, the `repeat`-frame loop (per frame the upload; from frame 2 on the version's kernels) and the copy-back of `Tn` and `Bn`; after `HPCPERF_ROI_END_SYNC` a device-error check (exit 1; the implementation's device calls are unchecked, as upstream's), `impl_release()` (device frees), the golden capture of `Tn` and `Bn`, and the CPU reference `merge_ref` over the stored frames with the max-error comparison (`HPCPERF_CPU_REFERENCE=1` only). Nothing is excluded. Before the split the single entry excluded three pieces of work the code did after the device set-up -- the generation of the initial background/threshold, the generation of every frame and the per-frame CPU reference (`HPCPERF_CPU_REFERENCE=1` only) -- and held upstream's timer and print; now the first two precede the ROI and the third follows it. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 281 (5 source files, cuda/ + common/: driver `main.cu` 106, `common/reference.h` 16, `impl/impl.h` 17, `impl/split.cu` 84, `impl/merged.cu` 58; non-blank non-comment lines, recounted 2026-11-24 after the split into versions -- method in level1/README.md; one executable compiles the driver, `reference.h`, `impl.h` and one version: 223 (split) or 197 (merged))
HIP: 281 (5 source files, hip/ + common/; same split)
