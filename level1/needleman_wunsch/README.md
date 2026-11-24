# Needleman-Wunsch

Needleman-Wunsch global sequence alignment (dynamic programming).

## Source

Source suite: Rodinia (cuda/nw)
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
| `cuda/needle.cu` | the **driver** (frozen; with `cuda/impl/`): the arguments, the two sequences generated into row 0 and column 0 of `input_itemsets` (`srand(7)`, `rand() % 10 + 1`), the poisoned result buffers (traceback, score), `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `score`, `#define TRACEBACK`, result.txt and the capture of `traceback` |
| `cuda/impl/impl.h` | the **interface**: `Input {itemsets, max_rows, max_cols, penalty}` (`itemsets` may be used as working memory: the driver does not read it afterwards), `Output {score, traceback, traceback_cap, traceback_n}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `needleman_wunsch_cuda`): the BLOSUM62 table, the substitution-score matrix `referrence` and the DP matrix `output_itemsets` (both allocated here now), the gap-penalty boundary, device allocation, the uploads, both anti-diagonal sweeps, the copy-back, the score and the host traceback into `Output.traceback` |
| `cuda/impl/needle.h`, `cuda/impl/needle_kernel.cu` | upstream's `BLOCK_SIZE` (16, the only launch configuration) and kernels, moved unchanged (byte-identical) |

All files keep upstream's CRLF line endings. The traceback is now always computed by the implementation (it is the result); `TRACEBACK` controls only result.txt and its capture in the driver. Upstream's progress lines `Processing top-left matrix` / `Processing bottom-right matrix` are printed before the ROI (stdout unchanged otherwise), the `WG size of kernel` line and the unused `gettime` are removed. Kernels, launch configuration and the order of the device calls are upstream's; the SASS of both kernels is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the outputs are unchanged by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/needleman_wunsch -B build/needleman_wunsch/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/needleman_wunsch/cuda
```

## Run

```bash
cd <run dir> && ./build/needleman_wunsch/cuda/needleman_wunsch_cuda 2048 10     # writes result.txt (the TRACEBACK path, defined in the source)
```

## Validation

Correctness = the traceback values (written to result.txt by the TRACEBACK code path, enabled in the source: `#define TRACEBACK` in `cuda/needle.cu`, where upstream's Makefile passed `-DTRACEBACK`; captured as `traceback`, i32 in file order) and the global alignment score (the DP cell (dim, dim) of the copied-back matrix, captured as `score`, i32) byte-identical to the frozen B200 golden reference `reference/<input_id>.json` (rules in `inputs.yaml` `golden:`). The added check `verify.py` (reproduces the glibc rand() input, recomputes the DP matrix on the CPU, walks the upstream traceback comparing all values, and compares the score with the binary's capture) validated that reference once and runs only on request (below). As in verify.py the DP matrix itself is not compared, only the outputs derived from it.

**What is compared, and why (2026-10-28).** Needleman-Wunsch's result is the optimal global alignment of the two sequences: its score and an optimal alignment. Upstream writes only the traceback (with `TRACEBACK`), and that traceback starts at the cell (dim - 1, dim - 1) (`max_rows - 2`), so it covers the alignment of the first dim - 1 symbols of each sequence; the values along it (2,124 of the 4.2M DP cells at n2048) determine the path through upstream's own tie rule (diagonal, then left, then up). The DP matrix is an implementation intermediate (a linear-space or score-only implementation would not produce it) and is not compared. What the traceback does not contain is the score of the full sequences, the cell (dim, dim): the kernels compute the last DP row and column (2 dim + 1 cells), but before 2026-10-28 no compared output depended on them -- a sweep that skips them, or leaves the last row stale, passed (the traceback is identical, the score is then 0 / wrong instead of 21 / 210 / 325). `score` closes that. Measured 2026-10-28 (B200, `hpcperf_golden.py run` against scratch references of this spec, all three inputs): legitimate variants -- 32x32 and 64x64 tiles (`RD_WG_SIZE`), a plain one-thread-per-cell anti-diagonal wavefront in global memory, 32x32 tiles on a tile wavefront with a sequential row-major schedule inside each tile -- pass; wrong ones fail: gap penalty 11 instead of 10, boundary row/column 0 or -(i - 1) p, the substitution score of the neighbouring column, a local-alignment floor at 0, the bottom-right tile not computed, upstream's traceback with left preferred over diagonal (traceback), and the last row and column skipped or the last row left stale (score only: the traceback still matched). A skipped top-right tile (at n2048 its cells left at 0 instead of -20,073..-20,462) passes: it reaches no optimal path, so traceback and score are those of the correct computation.

```bash
ctest --test-dir build/needleman_wunsch/cuda --output-on-failure   # golden run of the registry's default input
python3 tools/golden/hpcperf_golden.py run level1/needleman_wunsch [<input_id>]   # the same for any registered input
```

**Correctness switch.** The binary has no built-in CPU check (nothing to skip, so it prints no `SKIP_VERIFY`); its CPU reference is `verify.py`, which a plain run, ctest, `tools/inputs` and `tools/timing` never run and nothing falls back to. `tools/golden/hpcperf_golden.py make` runs it once, offline (`HPCPERF_CPU_REFERENCE=1`, `HPCPERF_GOLDEN_DUMP`), to validate the golden reference. `HPCPERF_GOLDEN_DUMP=<dir>` makes the binary capture its output. See [tools/golden/README.md](../../tools/golden/README.md).

**Fixes (HPC-Performance-AI, 2026-11-24; host code, registered outputs unchanged).** (1) Upstream allocates the substitution-score matrix `referrence` with `malloc` and fills only rows and columns >= 1, but the traceback reads row 0 / column 0 when it reaches i == 0 or j == 0 (the kernels never do); both are now set to 0 inside the ROI -- the value a fresh allocation held in every run and the one verify.py's CPU traceback assumes (`np.zeros`). (2) The traceback loop condition was `i>=0, j>=0` (comma operator: only `j>=0` was tested, so i < 0 did not end the loop, which then read `referrence[-max_cols + j]` and uninitialized `nw`/`w`/`n`); it is now `i>=0 && j>=0`. No registered input reaches i < 0 (CPU replay of all three). (3) Upstream wrote result.txt inside the traceback loop; the traceback values now go to a host buffer (at most 2 (dim + 1) values; overflow is an error, exit 1) and result.txt (same header and `%d ` per value) and the golden capture are written from it after the ROI (since 2026-11-24 the buffer is the driver's `Output.traceback`, capacity 2 (dim + 1)).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/needle.cu`: before `HPCPERF_ROI_BEGIN_SYNC` the two sequences generated with `srand(7)` / `rand()` into row 0 and column 0 of `input_itemsets`, the poisoned traceback buffer and score, upstream's two progress lines and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the BLOSUM62 substitution-score matrix (with its zeroed row 0 / column 0), the gap-penalty boundary, the host and device allocations, the uploads, both anti-diagonal sweeps (`needle_cuda_shared_1` top-left, `needle_cuda_shared_2` bottom-right), the copy-back of the DP matrix, the score and the host traceback into the buffer. No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a failed allocation, launch or copy exits 1), `impl_release()` (host and device frees), the golden capture of `score`, result.txt -- skipped in a measurement run (`HPCPERF_SKIP_OUTPUT=1`, set by tools/timing and `hpcperf_inputs.py measure`; the file lies outside the ROI and only lengthened the run; ctest and the checks never set it) and the capture of `traceback` from the buffer, clean-up. Not pure insertions: the three fixes above and the split. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 365 (5 source files, cuda/ + common/: driver `needle.cu` 90, `impl/impl.h` 17, `impl/default.cu` 132, `impl/needle.h` 9, `impl/needle_kernel.cu` 117; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: - (pending)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: max_rows
- fixed: penalty 10 (upstream default)
- footprint: footprint = 2 x 4 B x (n + 1)^2 (reference, matrix); n a multiple of the 16-wide block
- default input: `n2896-p10`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `n1024-p10` | s | max_rows 1024, penalty 10 | 8.0 |
| `n2896-p10` | m | max_rows 2896, penalty 10 | 64.0 |
| `n5008-p10` | l | max_rows 5008, penalty 10 | 191.4 |
