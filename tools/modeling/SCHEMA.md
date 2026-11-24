# tools/modeling -- model record format (DRAFT, `hpcperf-model-record-1`)

Status: draft of 2026-11-03; `record.py` produces it for Level 1 inputs. It fixes what the performance model
takes as input and what it predicts, so that a baseline and every optimized version of a benchmark
are described by the same fields.

## Purpose

The model exists to rank and estimate optimizations cheaply: given a proposed change, estimate the
time of the measured region (ROI) on a registered input without running that input. One record
describes one point:

```
key = (level, benchmark, input_id, impl_id, platform_id)
```

`input_id` is a registered input (`inputs.yaml`), `impl_id` names a version of the code (the
baseline, or one agent iteration), `platform_id` is the `tools/timing` platform
(`nvidia-b200.cuda13.2`). The problem is held fixed while the implementation changes; the platform is
held fixed within one campaign.

## When a field is known

Every field carries one of five stages. The model may only use fields of a stage that is available
at prediction time.

| Stage | Known after | Cost | Source |
|---|---|---|---|
| `P` problem | nothing: the registry and the input files | none | `inputs.yaml`, input files |
| `B` build | compiling the implementation | seconds | `cuobjdump --dump-resource-usage`, SASS |
| `S` structure | one traced run (CUDA API and device activity) | one run | nsys, `features.py` |
| `C` counters | Nsight Compute passes | 1-3 runs + ~0.17 s per profiled kernel | ncu (see "Counter collection") |
| `O` outcome | the measured run | the target run itself | `tools/timing` run record |

`S` and `C` are properties of the implementation on a given input. For a new implementation they are
obtained on a **small registered input** of the same benchmark (cheap) and carried to the target
input by the counter model of the baseline. The two models:

- counter model: (`P`, implementation) -> `S`, `C` on any input of the benchmark: per kernel, a
  formula of the input's params derived from the code (workloads/<benchmark>.py), checked against the
  counters of every registered input;
- time model: (`S`, `C`, platform) -> `O`.

## Record layout

```json
{
  "schema": "hpcperf-model-record-1",
  "key": {"level": 1, "benchmark": "lud", "input_id": "s16384", "impl_id": "baseline",
          "platform_id": "nvidia-b200.cuda13.2"},
  "problem": {},
  "implementation": {"source": {}, "static": {}, "structure": {}, "work": {}},
  "platform": {},
  "outcome": {},
  "provenance": {}
}
```

Units: seconds, bytes, counts; FLOPs count an FMA as 2. `null` means not collected or not observable,
never 0.

### `problem` (stage P unless marked)

| Field | Meaning | Source |
|---|---|---|
| `workload_sha256` | sha256 of `hpcperf_inputs.py identity` (args, env, input file hashes, registry blob) | registry |
| `params` | the registry `params` of the input, verbatim | `inputs.yaml` |
| `size` | numeric size descriptors defined per benchmark: `elements`, `input_bytes`, `outer_iters` (time steps / repeats fixed by the input), and benchmark-specific ones (`n`, `nnz`, `nodes`, `edges`, ...) | per-benchmark descriptor (to write) |
| `working_set_bytes` | device bytes the ROI touches, estimated from `size`; compared with the L2 capacity it decides whether the bandwidth that bounds memory traffic is L2's or DRAM's | per-benchmark descriptor (to write) |
| `data_stats` | data-dependent inputs only: row / degree distribution of the input data (mean, max, coefficient of variation) | computed once from the input file |
| `predictability` | `params` (work follows from `params`), `data` (also from `data_stats`), `dynamic` (needs `dynamic`) | per benchmark |
| `dynamic` (stage O of the baseline) | quantities fixed by the problem but known only after a run: iterations to convergence, inner solver iterations per step, BFS frontier sizes. Measured on the baseline and held fixed; a change that alters them (another solver, a precision change) must say so, and they are measured again | application log / counters |
| `runtime_config` | GPUs, ranks, threads | `inputs.yaml` |

### `implementation`

`source` (identity): `impl_id`, git commit and dirty flag, sha256 of the benchmark directory and of
the executable, compiler and flags, compile-time configuration (NPB class, miniWeather build tag).

`static` (stage B), one entry per kernel (mangled name): `regs`, `smem_static_B`, `local_B` (spills),
`stack_B`, `const_B`; from `cuobjdump --dump-resource-usage` (e.g. `lud_internal`: REG 31, SHARED 3072,
LOCAL 0). Occupancy limits need the block size, so they live in `work`.

`structure` (stage S), over the ROI, per rank:

| Field | Meaning |
|---|---|
| `kernels` | one entry per (kernel, grid, block, dynamic shared memory): `launches` |
| `launches`, `kernel_types`, `streams` | totals |
| `sync_calls`, `ctx_sync_calls`, `memcpy_calls`, `copies` | synchronizing API calls, of them the ROI markers' cuCtxSynchronize; copies per direction (`h2d`, `d2h`, `d2d`): count, bytes, `sizes` ({bytes: count}) and `first_sizes` (the first 8 in issue order); memsets |
| `segments` | segments.py: segments, issue / outside / blocking / busy / critical time, `idle_outside_s` (no CUDA call in flight and no device activity: the host time the ROI model uses, `workload_check.host_time` = it x clean / profiled ROI) |
| `per_step` | the same divided by `steps` when the input has steps |

`features.py` gives all but the per-config grouping today.

`work` (stage C), from Nsight Compute:

| Field | Per | Meaning | Metric |
|---|---|---|---|
| `flop_fp64`, `flop_fp32`, `flop_fp16` | (kernel, config) | add + mul + 2 x fma, per precision | `smsp__sass_thread_inst_executed_op_{d,f,h}{add,mul,fma}_pred_on.sum` |
| `tensor_inst` | (kernel, config) | tensor-pipe instructions (FLOPs per instruction depend on the shape) | `sm__inst_executed_pipe_tensor.sum` |
| `inst` | (kernel, config) and ROI | warp instructions executed | `smsp__inst_executed.sum` |
| `l2_bytes`, `l1_bytes` | (kernel, config) and ROI | L2 / L1 traffic | `lts__t_bytes.sum`, `l1tex__t_bytes.sum` |
| `dram_read_B`, `dram_write_B` | ROI only | DRAM traffic in the real cache state | `dram__bytes_{read,write}.sum` (range mode) |
| `dram_bytes_cold` | (kernel, config) | DRAM traffic with caches flushed before the kernel: an upper bound, not the real traffic | same metric, kernel replay |
| `grid`, `block`, `smem_dyn_B`, `waves_per_sm`, `occupancy_limits` | (kernel, config) | launch shape and what limits occupancy | `launch__*` |
| `achieved_occupancy` | (kernel, config) | | `sm__warps_active.avg.pct_of_peak_sustained_active` |
| `roi_totals` | ROI | per-config values x `structure.kernels[].launches`, summed | derived |
| `check_inst` | ROI | `roi_totals.inst / range inst - 1`: the error of the per-config sampling | derived |

### `platform` (fixed per platform)

| Field | Meaning | Source | Status |
|---|---|---|---|
| `device` | the `hpcperf-device-1` descriptor plus SM count, L2 bytes, shared memory and registers per SM | `probes/device.py`, ncu device attributes | available |
| `peaks` | attainable FLOP/s per precision, DRAM and L2 bandwidth | microbenchmarks | to write |
| `latency` | launch gap, synchronization round trip, small-copy latency, ROI begin/end costs | `microbench/` | available (B200) |
| `copy_bw` | host-device copy bandwidth per direction | microbenchmark | to write |
| `conformance` | the `tools/timing` platform record | `platforms/<id>.json` | available |

### `outcome` (stage O)

| Field | Meaning | Source |
|---|---|---|
| `roi_s`, `runs_s`, `spread` | median ROI of the clean runs, each run, (max - min) / median | `tools/timing` run record |
| `breakdown` | ROI shares: kernel, copy, launch_sync, host (and mpi for Level 3) | `breakdown.py` |
| `kernel_time_s` | per (kernel, config): summed duration in the profiled run | nsys trace |
| `eps` | per kernel: the attained fraction of the bound the time model computes (README, "Target model") | computed by the model from `work`, `platform`, `kernel_time_s`; not stored by `record.py` |
| `correct` | verdict of the registered check (golden reference) for this implementation on this input; a record without PASS is not a valid optimization result | `tools/inputs` check |
| `fom` | the application's own figure of merit | run record |

### `provenance`

Run ids of the timing run and of the ncu runs, nsys and ncu versions, the metric list version,
replay mode, cache and clock control, the sampling rule, git commit.

## What an optimization changes

The problem block never changes. What a change does to the other blocks decides how well it can be
predicted without running it:

| Change | Fields that move | Predictable from |
|---|---|---|
| fuse or split kernels | `structure.launches`, `static`, `work.l2_bytes` / DRAM (fewer round trips); FLOPs unchanged | B + S + C on a small input |
| remove synchronizations or copies | `structure.sync_calls`, `structure.copies` | S on a small input |
| tiling, shared memory, reuse | `work.l2_bytes` / DRAM down, `static.smem`, occupancy | C on a small input |
| precision change | `work.flop_*` move between precisions, bytes down; `problem.dynamic` may change; correctness must be re-checked | C, plus a re-measured `dynamic` |
| launch configuration, unrolling, coalescing | F unchanged; L1/L2 bytes (coalescing), `eps` | only `eps` moves: the hardest case |
| another algorithm or solver | `problem.dynamic`, everything else | a new baseline |

## Evaluating a proposed change without the target run

1. Build it: `static` (B).
2. Run the smallest registered inputs of the benchmark that keep the same code path, traced and
   under ncu: `structure` and `work` at small sizes (S, C).
3. Carry them to the target input with the benchmark's workload formulas (the change rewrites the
   formulas it touches).
4. Time model: `structure` and `work` at the target, `platform`, `eps` (the baseline's per kernel,
   or learned from `static` and launch shape) -> predicted ROI time.
5. Only the selected candidates are measured on the target input; the measured `outcome` is compared
   with the prediction and becomes training data.

## Counter collection (pilot of 2026-11-03; third pass 2026-11-10)

Nsight Compute passes per input, all restricted to the ROI through the markers' NVTX range
(`--nvtx --nvtx-include "hpcperf:roi/"`), started under `level3/tools/l3_clean_env.sh` (ncu stores
the process environment in its report):

1. **range**: `--replay-mode app-range`: one result for the whole ROI, the real kernel sequence and
   cache state. Hardware counters only; Nsight Compute refuses SASS metrics (the FLOP counts) in
   range replay. Gives the ROI `inst`, `l2_bytes`, `l1_bytes`, DRAM read / write, GPU time.
2. **kernels**: `--replay-mode kernel --filter-mode per-launch-config --launch-count 1`: one profiled
   instance per (kernel, grid, block, shared memory), weighted with the launch counts of the nsys
   trace of the same input.

Measured on `lud s2048` (dgx003, 1 x B200, ncu 2026.1.1):

| Check | Result |
|---|---|
| range pass | 1 replay pass, 2.8 s wall |
| kernel replay of all 382 ROI kernels | 65 s (~170 ms per kernel) |
| per-launch-config sampling | 255 of 382 kernels profiled, 39 s; weighted totals vs all 382: `inst` 0.00 %, FFMA 0.00 %, `l2_bytes` +0.05 %, duration +0.08 % |
| range `inst` vs sum over all kernels | equal (431,549,056) |
| FP32 FLOPs vs the LU count 2/3 n^3 | 5.920e9 vs 5.727e9 (+3.4 %) |
| DRAM read: range / kernel replay (caches flushed) / application replay without flush | 1.68e7 / 7.58e8 / 768 bytes |

The last row is why DRAM traffic is taken only from the range pass: the 16.8 MB matrix of `s2048`
stays in the 126.5 MiB L2, so per-kernel DRAM bytes depend on the cache state, not on the code alone.

Pilot over the 14 inputs registered on 2026-11-03 (all rc 0; 56 min of GPU time in total, of which
cg class D's range pass took 17 min -- three application replays, each regenerating the matrix on the
CPU -- and the kernels passes of lud s16384 / s24576, 2,047 / 3,071 shapes, 7 / 12 min):

| Check | Result |
|---|---|
| `check_inst` | 0.000 % on 11 inputs, +0.33 % on both srad_v1 inputs, +4.1 % on pathfinder (13 launches of one shape, the last one does 10 of 20 rows): inputs with at most 500 ROI launches have every launch profiled since |
| FLOPs vs the algorithm's count | floyd_warshall n^3 x reps exact (both inputs); pagerank 2 x edges x iterations -0.05 %; mg class D vs NPB's 58 x nit x N^3 -0.63 %; lud vs 2/3 n^3 +3.15 % at both n (a constant factor) |
| DRAM bytes vs a formula | lud s24576: n^3 / 6 -0.36 % (the trailing update reads and writes the remaining matrix) |
| per-unit constants | spmv 22 FLOP per row and 6.55 DRAM bytes per FLOP, spadd 4 FLOP per stored entry, srad_v1 70.45 FP32 + 19 FP64 FLOP per pixel and iteration -- identical at both sizes |
| DRAM across the L2 capacity | spadd: m 1e5 (matrices ~36 MB, inside the 126.5 MiB L2) to 1e6 (~360 MB) multiplies DRAM reads per repeat by 10^2.71: DRAM traffic needs the working set against the L2, not a power law |

### Since the Level 1 rule (2026-11-10)

The ROI now holds the allocations, uploads and the copy-back, and no warm-up runs before it. Two
consequences for the counters, and a third pass:

- the **range** pass's DRAM and L2 bytes now include the copies' traffic, and its cache state at the ROI
  start is the real one (flushed once by ncu, then filled by the uploads);
- every pass runs with `CUDA_MODULE_LOADING=EAGER`, as `tools/timing` measures Level 1;
- 3. **real**: `--replay-mode application --cache-control none`: every ROI launch profiled in the real
  kernel sequence and cache state (the first `REAL_LIMIT` = 1000 launches when the ROI has more; the
  per-shape means are then weighted with the nsys launch counts), traffic counters only. It gives the
  per-kernel DRAM bytes the cache model has to predict, separated from the copies.

First real pass, `daxpy size4000000` (x and y 32 MB each, 500 launches; 27 s): the first launch read
7.6 MB from DRAM of its 64 MB footprint, every later launch 0.3 MB read + 0.3 MB written. The profiler adds
no DRAM traffic of its own here (empty launches under the same command: 0.000-0.002 MB), so those are the
kernel's own misses.

What the L2 keeps (`microbench/l2_cache.cu`, B200, 2026-11-10; DRAM bytes by ncu application replay without
cache control, one process per configuration -- `state` mode; file `build/modeling/platform/l2_state-20261110/`).
Caveat (2026-11-24): the uploaded host buffer was `malloc + memset(0)`, which GCC turned into calloc, so these
uploads read lazily zero-filled pages, not a buffer the host wrote; l2_cache.cu now writes a non-zero byte, and
the table is to be measured again:

| S (MiB) | 1st read after an upload into a fresh L2 (the start of a Level 1 ROI): DRAM share | same, L2 first filled with 1 GiB of other clean / dirty data | 2nd read (re-use): DRAM share |
|--:|--:|--:|--:|
| 8 | 0 % | 55 / 88 % | 0 % |
| 32 | 4.5 % | 100 / 100 % | 0 % |
| 64 | 21 % | 100 / 100 % | 0.6 % |
| 80 | 23 % | 100 / 100 % | 12 % |
| 88 | 37 % | 100 / 100 % | 33 % |
| 96 | 49 % | 100 / 100 % | 62 % |
| 112 | 83 % | 100 / 100 % | 96 % |
| 128 | 97 % | 100 / 100 % | 98 % |

- the capacity a working set can re-use is ~80 MiB, not the 126.5 MiB of `l2_bytes` (the knee lies between
  80 and 96 MiB); with dirty lines resident (written data) the knee moves lower (64 MiB: 16 % misses);
- an upload stays in the L2 only when the L2 holds nothing else: in a fresh process (the Level 1 ROI start)
  most of it does, after other data it does not (copy-engine writes do not displace resident lines);
- the second read of 64 MiB takes 8-10 us against 13-19 us for the first: about 2x for a streaming read.
- sync copies (`copy_alloc.cu`): pageable H2D 3.7 us + ~14 GB/s (9.5 GB/s at 1 GiB), pinned 55 GB/s; D2H into
  pageable memory never touched before (a result buffer malloc'd for the copy-back) 3.6 GB/s at 1 GiB
  against 13.4 GB/s touched; cudaMalloc ~83 us and cudaFree ~86 us up to 16 MiB (264 / 832 us at 1 GiB).
  Caveat (2026-11-24): that measurement (schema copy-alloc-1) took its "untouched" and "first" buffers from
  malloc; below 32 MiB glibc's dynamic mmap threshold handed out heap pages earlier repetitions had touched, and
  the "first" copy-back's `malloc + memset(0)` became a calloc, so those curves mix touched and untouched pages
  below 32 MiB (the 1 GiB figures are untouched pages). copy_alloc.cu now uses fresh mmap'd pages per repetition
  and writes non-zero bytes (schema copy-alloc-2); to be measured again.
  A pageable H2D cudaMemcpy may return before its DMA finishes (CUDA documents this): the next kernel then
  absorbs the tail.

Open points of the method:

- Per-launch-config sampling assumes that launches with the same name and shape do the same work.
  That holds for dense and stencil codes and fails for data-dependent ones (BFS frontiers, sparse
  rows per block); `check_inst` measures the error per input.
- Inputs whose ROI has thousands of distinct launch shapes (`lud s24576`: 3,071) cost minutes per
  input in the kernels pass; applications with a long set-up pay it once per range replay pass.
- Clocks are locked by ncu (`--clock-control boost` default); ncu durations are never used as time.
- Level 3 has no ROI markers: the window has to come from `nvtx_range` (WarpX) or a launch range.

## Status

| Block | Produced by | Open |
|---|---|---|
| problem | `problem.py`: registry params, NPB class headers, size / repeat params, predictability (first classification, `predictability_checked: false`), workload hash, `data_stats` from input-file headers (pagerank) | per-benchmark working-set formulas; `dynamic` from logs |
| counter model | `workloads/<benchmark>.py`, checked by `workload_check.py`; since 2026-11-10 also the ROI's copies, allocations and frees (Level 1 rule), the arrays each kernel reads / writes (footprint, checked against the flushed-cache DRAM reads) and host work terms | every Level 1 ROI is under the Level 1 rule (f89a2f6), 46 benchmarks since the Kokkos Kernels ports were removed (2026-11-24); counts to be redone on new runs; per-shape instruction constants for mg; FP64 division FLOPs |
| static | `static.py`: resources per kernel, SASS instruction classes | -- |
| structure | `features.py`: launches per shape, copies, syncs; `segments.py`: segments between blocking calls | -- |
| work | `counters.py`: range and kernels passes, weighting, `checks` | -- |
| platform | timing record device descriptor, `microbench/peaks.cu` | -- |
| outcome | timing run record, `breakdown.py` | the check verdict per implementation |
| record | `record.py` | -- |
