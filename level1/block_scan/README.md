# Block Scan

Block-level exclusive prefix sum (`cub::BlockScan::ExclusiveSum` plus the tile aggregate) of one 1024-int tile, in 18
variants (3 BlockScan algorithms x 6 threads/items splits); every one of the `grid_size` thread blocks scans the same
tile into the same output (a throughput replication, as in CUB's example_block_scan). The scan is CUB's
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
./build/block_scan/cuda/block_scan_cuda 2227104 100
```

## Validation

Golden reference (tools/golden): a plain run captures the scan output of each of the 18 variants after its timed launches (`scan.<algorithm>.t<threads>.i<items>`, 1024 prefix sums + the aggregate, int, compared exactly). Upstream checked the first of 100 untimed warm-up launches; those launches are removed (Level 1 ROI rule), so the capture and the CPU check (`HPCPERF_CPU_REFERENCE=1`) now read `d_out` after the timed launches -- every launch writes the same bits, so the references frozen while the warm-ups existed (the frozen `basis` text in inputs.yaml still names the warm-up launch) apply unchanged. Before the timed launches `d_out` (and its host copy) is poisoned (all-ones bytes, -1), excluded from the ROI and outside the chrono timer, so timed launches that do not run leave -1 in the capture and fail the check. `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`). The upstream CPU reference (`memcmp` with the host prefix sums from `Initialize`) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/block_scan/cuda --output-on-failure
```

**What the benchmark computes.** As in CUB's `example_block_scan.cu` (from which HeCBench's blockScan is derived), each of the 18 variants computes the exclusive prefix sum of one 1024-int tile plus the tile's total (the aggregate), with one thread block; `grid_size` only replicates that identical block computation (every block loads the same `d_in` tile and stores the same 1025 ints to the same `d_out`) to saturate the GPU for the throughput figure `TILE_SIZE * grid_size / time` (CUB's own default grid size is 1). Upstream checks, after the first (warm-up) launch only, `memcmp` of `d_out` with the host prefix sums and the aggregate from `Initialize`; here that check runs after the timed launches, offline only. Consequently the two performance inputs have byte-identical references, and no output-based check can tell how many of the `grid_size` blocks -- or of the timed launches -- ran: measured 2026-10-28, a candidate that launches one block passes all inputs. Under the benchmark's mathematical semantics (one tile scan per variant) the replicated blocks are redundant work, so their number is not a correctness property and no grid-size requirement is imposed; it only makes the throughput figure of such a candidate meaningless. Making it observable needs per-block distinct tiles and outputs (`grid_size x 1025` ints, 9.1 GB each way at 2227104 blocks), which turns the on-chip block-scan throughput test into a DRAM-bandwidth test -- a workload change (class E), reported, not implemented.

**Correctness probe (`probe-randsigned`).** Upstream's tile `h_in[i] = i % 17` is a fixed pattern of small non-negative values (prefix sums <= 8166), scanned by all 18 variants: a scan that never reads `d_in` (the closed form of the pattern), the 1025 frozen output values written as constants, a scan in f32 (exact up to 2^24) or in 16-bit integers (exact up to 32767), and one scan copied into all 18 outputs reproduce every output of both performance inputs byte for byte (measured 2026-10-28). The registry's correctness-probe input `probe-randsigned` (`block_scan_cuda 2227104 100 --probe`; `inputs.yaml` `purpose: correctness-probe`: never timed, never the default) runs the same 18 kernels and launches on tiles selected in set-up only (`InitializeProbe`): each variant gets its own tile of signed values uniform in [-2^21, 2^21) from a splitmix64 stream with a fixed per-variant seed, so the 18 expected outputs differ, the prefix sums span -6.2e7 .. 6.6e7 (33 to 961 of the 1024 beyond 2^24 per variant) and no partial sum can overflow `int`. Measured on the B200 against a scratch reference: those five candidates fail (the copy in 17 of the 18 variants, the others in all 18), and so do an inclusive or shifted scan, a missing or short aggregate, a half tile and a dropped last item (all of which the performance inputs also catch); warp-local stitching fails the 15 variants with more than one warp and per-thread stitching the 15 with more than one item per thread (on every input); the legitimate alternatives -- the other CUB scan algorithm, an inclusive scan minus the item, a 64-bit scan, a serial and a Hillis-Steele shared-memory scan, `cub::DeviceScan` on the tile, one block instead of `grid_size` -- pass. The rule stays `exact`: integer addition is associative, so every correct evaluation order on any architecture gives the same bits. ctest `block_scan_probe` runs it against its frozen reference `reference/probe-randsigned.json` (about 60 s, like the default input).


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** The region of interest `tools/timing` measures is marked with `hpcperf_roi.h` in `cuda/main.cu` and `hip/main.cu` (`Test<>`), under the Level 1 rule (from the input in host memory to the checked result in host memory). One entry per variant, no shared set-up (18 entries on CUDA, 15 on HIP; they sum). Before each `HPCPERF_ROI_BEGIN_SYNC`: the variant's tile and host reference generated in host memory (`Initialize`, or `InitializeProbe` with `--probe`) and `cudaFree(0)` (`hipFree(0)`), the device context. Inside: the device allocation, the upload, the variant's banner print, the `repeat` timed launches with upstream's chrono timer, and the copy-back of the 1025 output ints. Excluded inside: the golden poison of `d_out` and its host copy before the timed launches. After each `HPCPERF_ROI_END_SYNC`: a device-error check (the launches are unchecked, as upstream; a pending launch error prints `CUDA error: ...` and exits 1), the CPU check only with `HPCPERF_CPU_REFERENCE=1`, the golden capture, and the `Average kernel time` / throughput prints. Not pure insertions: upstream's 100 untimed warm-up launches per variant are removed and its check of the first warm-up launch now checks the timed launches' output, after the ROI. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 208 (1 source file, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 202 (1 source file, hip/ + common/)
