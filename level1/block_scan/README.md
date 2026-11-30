# Block Scan

Block-level exclusive prefix sum (`cub::BlockScan::ExclusiveSum` plus the tile aggregate) of each of `grid_size`
1024-int tiles, one thread block per tile (task redefined 2026-11-29, see "Task redefinition" below: upstream, as CUB's
example_block_scan, had every block scan the same tile into the same output, a throughput replication); upstream ran 18
variants (3 BlockScan algorithms x 6 threads/items splits), here one version per algorithm at upstream's first split. The scan is CUB's
(`cub/block/block_{load,store,scan}.cuh`, the CCCL headers of the CUDA Toolkit; no separate install); the HIP port uses
hipCUB (`hipcub/block/*.hpp`, part of ROCm) and, as upstream's HIP version, runs 15 variants (the three 32-thread x
32-item variants are commented out).

## Source

Source suite: HeCBench (src/blockScan-cuda, src/blockScan-hip)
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
| `cuda/main.cu` | the **driver** (frozen): the arguments, the `grid_size` tiles and the host reference prefix sums and aggregates (`Initialize`; `--probe` = a per-version seed) in host memory, the poisoned output, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the banner, the CPU check (`HPCPERF_CPU_REFERENCE=1` only, now `memcmp` on the host copy) and the golden capture |
| `cuda/impl/impl.h` | the **interface**: `TILE_SIZE` = 1024, `Input {h_in, grid_size, repeat}`, `Output {h_out}` (`grid_size` x 1024 prefix sums + `grid_size` aggregates), `impl_run`, `impl_release`, `impl_version` (names the captured output and selects the probe data's seed) |
| `cuda/impl/<version>.cu` | one **implementation** per version: `BlockPrefixSumKernel` with its BlockScan algorithm, device allocation, the upload, the `repeat` launches (block b scans tile b), the copy-back of the `grid_size` x 1025 ints |
| `hip/` | the same layout for HIP (untested: no ROCm) |

| version (`inputs.yaml` `versions:`) | executable | `cub::BlockScan` algorithm | golden output |
|---|---|---|---|
| `raking` | `block_scan_raking_cuda` | `BLOCK_SCAN_RAKING` | `scan.raking.t1024.i1` |
| `raking_memoize` | `block_scan_raking_memoize_cuda` | `BLOCK_SCAN_RAKING_MEMOIZE` | `scan.raking_memoize.t1024.i1` |
| `warp_scans` | `block_scan_warp_scans_cuda` | `BLOCK_SCAN_WARP_SCANS` | `scan.warp_scans.t1024.i1` |

The version is chosen only by which implementation is linked (one CMake target per version, the uniform Level 1 flags, no definitions). One launch configuration per version: upstream's first (threads, items per thread) pair, 1024 x 1 -- upstream ran each algorithm at 1024x1, 512x2, 256x4, 128x8, 64x16 and 32x32 (18 variants in one process; 15 on HIP), so the 15 outputs of the other pairs in the frozen references are no longer produced. With the split upstream's chrono timers, the `cudaDeviceSynchronize` that only served them, the "Average kernel time" / throughput prints and the golden poison of `d_out` are gone (each version is its own process; the driver poisons its host output instead; upstream's 100 untimed warm-up launches were already removed under the Level 1 rule). The never-set `g_verbose` input print is dropped. Kernel and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the outputs are bit-identical by construction (integer scan; not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/block_scan -B build/block_scan/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/block_scan/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/block_scan -B build/block_scan/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/block_scan/hip
```

## Run

```bash
./build/block_scan/cuda/block_scan_raking_cuda 8192 1   # <grid_size> <repeat>; likewise _raking_memoize_ and _warp_scans_; [--probe]
```

## Validation

Golden reference (tools/golden): a plain run of a version captures its scan output after the ROI as `scan.<version>.t1024.i1` (1024 prefix sums + the aggregate, int, compared exactly) -- the copied-back `d_out` after the last of the `repeat` launches (every launch writes the same bits). The driver poisons that host buffer (all-ones bytes, -1) before the ROI, so an implementation that writes nothing fails the comparison. The frozen B200 references `reference/<input_id>.json` hold the 18 outputs of the pre-split program (the frozen `basis` text in inputs.yaml still names the warm-up launch upstream checked); each version now produces exactly its own `outputs` of `inputs.yaml` `versions:`, and the per-version golden check is not wired yet (the golden tools have no version support). ctest runs every version's executable on the registry's default input (`g2227104`) and requires exit 0 (`block_scan_<version>_run`; a device error exits 1); the former golden ctests `block_scan_run` and `block_scan_probe` are gone with it. The upstream CPU reference (`memcmp` with the host prefix sums from `Initialize`, now on the host copy of the output) stays in the driver and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/block_scan/cuda --output-on-failure
```

**Task redefinition (2026-11-29, the user's decision, class E).** Upstream (as CUB's `example_block_scan.cu`, from which HeCBench's blockScan is derived) computed the exclusive prefix sum of one 1024-int tile (`h_in[i] = i % 17`) plus its aggregate, and `grid_size` only replicated that identical block computation -- every block loaded the same `d_in` tile and stored the same 1025 ints to the same `d_out` -- for the throughput figure `TILE_SIZE * grid_size / time`. All blocks but one were redundant work: no output-based check could tell how many ran (measured 2026-10-28, a candidate that launches one block passed every input), the earlier size tiers scaled only that replication (8 KB device footprint in every tier) and the kernel was 92-100 % of the measured ROI (tier campaign 2026-11-24). Now block b scans its own tile b: the input is `grid_size` x 1024 ints, signed values uniform in [-2^21, 2^21) from a splitmix64 stream (seed `0x5CA75EED`; every partial sum of one tile stays in [-2^31, 2^31 - 1024], no `int` overflow; upstream's `i % 17` is the same in every 17th tile and has a closed form, so the values are a project choice), and the output is the `grid_size` x 1024 tile-wise exclusive prefix sums followed by the `grid_size` aggregates. The device-code change is the tile offset of the load and store and the aggregate's index (`impl/<version>.cu`); the algorithms, the launch configuration and the order of the device calls are upstream's. The workload is now proportional to `grid_size` in data as well as in work (8196 bytes of device memory per tile), so the ROI includes the uploads and copy-backs of the tiles, as every Level 1 task does. Earlier text, for the record: As in CUB's `example_block_scan.cu` (from which HeCBench's blockScan is derived), each of the 18 variants computes the exclusive prefix sum of one 1024-int tile plus the tile's total (the aggregate), with one thread block; `grid_size` only replicates that identical block computation (every block loads the same `d_in` tile and stores the same 1025 ints to the same `d_out`) to saturate the GPU for the throughput figure `TILE_SIZE * grid_size / time` (CUB's own default grid size is 1). Upstream checks, after the first (warm-up) launch only, `memcmp` of `d_out` with the host prefix sums and the aggregate from `Initialize`; here that check runs after the timed launches, offline only. Consequently the two performance inputs have byte-identical references, and no output-based check can tell how many of the `grid_size` blocks -- or of the timed launches -- ran: measured 2026-10-28, a candidate that launches one block passes all inputs. Under the benchmark's mathematical semantics (one tile scan per variant) the replicated blocks are redundant work, so their number is not a correctness property and no grid-size requirement is imposed; it only makes the throughput figure of such a candidate meaningless. Making it observable needs per-block distinct tiles and outputs (`grid_size x 1025` ints, 9.1 GB each way at 2227104 blocks), which turns the on-chip block-scan throughput test into a DRAM-bandwidth test -- a workload change (class E), reported, not implemented.

**Correctness probe (`probe-randsigned`).** [Since the 2026-11-29 task redefinition the probe is the default input (8192 tiles) with a per-version seed; every performance input already has distinct signed tiles, the weaknesses described next concern the earlier one-tile task, and the probe's frozen reference -- like the golden references and the `golden:` block of `inputs.yaml` -- belongs to that earlier task and must be re-made by the correctness side.] Earlier text: Upstream's tile `h_in[i] = i % 17` is a fixed pattern of small non-negative values (prefix sums <= 8166), scanned by all 18 variants: a scan that never reads `d_in` (the closed form of the pattern), the 1025 frozen output values written as constants, a scan in f32 (exact up to 2^24) or in 16-bit integers (exact up to 32767), and one scan copied into all 18 outputs reproduce every output of both performance inputs byte for byte (measured 2026-10-28). The registry's correctness-probe input `probe-randsigned` (`block_scan_cuda 2227104 100 --probe`; `inputs.yaml` `purpose: correctness-probe`: never timed, never the default) runs the same 18 kernels and launches on tiles selected in set-up only (`InitializeProbe`): each variant gets its own tile of signed values uniform in [-2^21, 2^21) from a splitmix64 stream with a fixed per-variant seed, so the 18 expected outputs differ, the prefix sums span -6.2e7 .. 6.6e7 (33 to 961 of the 1024 beyond 2^24 per variant) and no partial sum can overflow `int`. Measured on the B200 against a scratch reference: those five candidates fail (the copy in 17 of the 18 variants, the others in all 18), and so do an inclusive or shifted scan, a missing or short aggregate, a half tile and a dropped last item (all of which the performance inputs also catch); warp-local stitching fails the 15 variants with more than one warp and per-thread stitching the 15 with more than one item per thread (on every input); the legitimate alternatives -- the other CUB scan algorithm, an inclusive scan minus the item, a 64-bit scan, a serial and a Hillis-Steele shared-memory scan, `cub::DeviceScan` on the tile, one block instead of `grid_size` -- pass. The rule stays `exact`: integer addition is associative, so every correct evaluation order on any architecture gives the same bits. Its frozen reference is `reference/probe-randsigned.json`; since the split the probe runs per version (`block_scan_<version>_cuda 2227104 100 --probe`, the driver derives the tile's seed from the version as before from the variant) and no ctest runs it until the golden check is wired per version.


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the tiles and host reference generated in host memory (`Initialize`; `--probe` = a per-version seed), the poisoned output and `cudaFree(0)` (`hipFree(0)`); inside exactly `impl_run(in, out)` -- device allocation, upload, the `repeat` launches, the copy-back of the `grid_size` x 1025 output ints; after `HPCPERF_ROI_END_SYNC` a device-error check (exit 1; the launches are unchecked, as upstream's), `impl_release()` (device frees), the banner, the CPU check (`HPCPERF_CPU_REFERENCE=1` only) and the golden capture. Nothing is excluded (the golden poison of `d_out`, formerly excluded inside the ROI, is gone). Before the split the ROI had one entry per variant (18 on CUDA, 15 on HIP) in one process, each with the variant's banner print inside; now one entry per run, prints after it. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 326 (5 source files, cuda/ + common/: driver `main.cu` 107, `impl/impl.h` 15, `impl/raking.cu`, `impl/raking_memoize.cu`, `impl/warp_scans.cu` 68 each; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md; one executable compiles the driver, `impl.h` and one version: 190)
HIP: 326 (5 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24; correctness-probe inputs are unchanged.

- basis: footprint; scaled: grid_size (task redefined 2026-11-29: one block per tile, distinct tiles)
- fixed: repeat 1 (pure repetition: every launch recomputes the same output from the same input)
- footprint: grid_size x (4 B x 1024 in + 4 B x 1025 out) = 8196 B x grid_size
- default input: `g8192-r1`; versions: raking, raking_memoize, warp_scans (each runs every tier)

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `g1024-r1` | s | grid_size 1024, repeat 1 | 8.0 |
| `g8192-r1` | m | grid_size 8192, repeat 1 | 64.0 |
| `g24576-r1` | l | grid_size 24576, repeat 1 | 192.1 |

The tiers of 2026-11-24 (`g278388-r1`, `g2227104-r1`, `g17816832-r1`: grid sizes of the one-tile task, 8 KB footprint each) were replaced with the task on 2026-11-29.
