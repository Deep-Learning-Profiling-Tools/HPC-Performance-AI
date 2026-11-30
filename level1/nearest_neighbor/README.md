# Nearest Neighbor

k-nearest-neighbor search over hurricane track records.

## Source

Source suite: Rodinia (cuda/nn, data/nn)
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
| `cuda/nn_cuda.cu` | the **driver** (frozen; with `cuda/impl/`): the command line, the records loaded from the file list (`loadData`) or generated (`--gen`, `genData`, below), the device queries of upstream's scaling calculation (`cudaGetDeviceProperties`, `cudaMemGetInfo`), the poisoned distance fields, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of the three outputs and the printed records |
| `cuda/impl/impl.h` | the **interface**: `LatLong`, `Record`, `Input {locations, numRecords, lat, lng, resultsCount, maxGridX, maxThreadsPerBlock, freeDeviceMemory}`, `Output {records}` (in and out: the implementation moves the k nearest records to the front, with their distances), `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `nearest_neighbor_cuda`): the limits derived from the device queries (`threadsPerBlock` = min(max threads per block, 256), the memory throttle) with the input-size check and the launch geometry, the host and device allocations, the upload, the kernel `euclid`, the copy-back of all distances and the host selection `findLowest` (now on a `Record *` instead of the `std::vector`) |

Upstream's dead `if (DEBUG)` block of prints (DEBUG is `false`) is dropped from the implementation. The device-error check after the ROI is now the standard one (`cudaDeviceSynchronize` + `cudaGetLastError`, `CUDA error: ...` and exit 1; before: `cudaGetLastError` only). The stdout of a run is unchanged. Kernel, launch configuration, the selection and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's and so is the floating-point instruction sequence of `findLowest` (cuobjdump / objdump of both B200 builds, 2026-11-24), so the output is unchanged by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/nearest_neighbor -B build/nearest_neighbor/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/nearest_neighbor/cuda
```

## Run

```bash
cd <run dir> && ./build/nearest_neighbor/cuda/nearest_neighbor_cuda build/nearest_neighbor/cuda/filelist_4 -r 5 -lat 30 -lng 90
cd <run dir> && ./build/nearest_neighbor/cuda/nearest_neighbor_cuda --gen 4194304 1 -r 5 -lat 30 -lng 90   # generated records
```

**Generated record sets (`--gen <records> [seed]`, 2026-11-24).** In place of the file list: the driver generates the records in host memory before the device context and the ROI with upstream's own generator, `data/nn/inputGen/hurricanegen.c` (Rodinia 3.1), ported into `cuda/nn_cuda.cu` (`genData`): per record the same `rand()` draws in the same order and arithmetic, the same `"%4d %2d %2d %2d %2d %-9s %5.1f %5.1f %4d %4d"` line (48 characters, as `loadData` keeps them) and lat / lng parsed from it exactly as `loadData` does. Differences: `srand(seed)` (default 1) instead of upstream's `srand(time(NULL))`, exactly `records` records (upstream rounds up to a multiple of 1024), the two draws of upstream's lat / lon expressions (unspecified evaluation order) sequenced left to right, and glibc's `rand()` (TYPE_3 additive feedback generator, Schrage-seeded, 310 draws discarded) reimplemented in the driver, so the records do not depend on the host's C library (equal to glibc 2.39's `srand` / `rand` for 9 seeds incl. 0, 2^31 and 2^32-1, 2e7 draws each). Checked 2026-11-24: upstream hurricanegen built with `srand(1)`, `hurricanegen 1024 1`, read through a file list, and `--gen 1024 1` give byte-identical output with `-r 1024 -lat 30 -lng 90` (every record ranked), and the generated record set equals the file's. An invalid count or seed exits 2 with a message.

## Inputs (size tiers, 2026-11-24)

The performance inputs are three size tiers by device footprint (rule: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"; per-input definitions in `inputs.yaml`); they replaced `cane4-k5`. The correctness probe `cane4-all` (the vendored files, `-r 42764`) is unchanged.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `cane512k-s1-k5` (default) | s | - | `--gen 524288 1`, k 5, lat 30, lng 90 | 6 |
| `cane4096k-s1-k5` | m | - | `--gen 4194304 1`, k 5, lat 30, lng 90 | 48 |
| `cane16384k-s1-k5` | l | - | `--gen 16777216 1`, k 5, lat 30, lng 90 | 192 |

Footprint = 12 x records bytes (the locations, the distances). k 5 and the query (30, 90) are upstream's run; the record counts are the powers of two of upstream's `gen_dataset.sh` in the tier ranges (hurricanegen's `cane512k` / `cane4096k` / `cane16384k`). Record positions have 0.1-degree resolution, so distances repeat in the larger sets: the l tier's 5 nearest records are all at distance 0, the m tier's 4th and 5th at the same distance 0.2 (run of 2026-11-24) -- a tie at the k-th distance leaves the reported record set to the implementation's tie order. The tiers have no frozen golden reference yet, so ctest `nearest_neighbor_run` (which runs the registry's default input) reports a missing reference until one is made.

## Validation

Correctness = the k reported nearest records and their distances against the frozen B200 golden reference `reference/<input_id>.json` (rules in `inputs.yaml` `golden:`), captured after the ROI as three outputs: `topk_distances` (the k distances `records[i].distance` sorted ascending, f32; printed with `%f`), `topk_records` (the k reported 48-character db lines, sorted bytewise, u8, exact) and `topk_record_distances` (the distance reported with each of those records, same order, f32); the distances within max |a - g| / (1 + |g|) <= 1e-4 - d0 (d0 = the golden's own deviation from the CPU distances). The added check `verify.py` (CPU recomputation of all distances from the db records: the sorted reported distances match the k smallest within 1e-4 (1 + |e|), every reported line is a db record reported at most as often as it occurs, each reported distance is its own record's distance, every record closer than the k-th distance is reported and none farther, and the k-th and (k+1)-th distances are not tied within 2x the tolerance) validated that reference once and runs only on request (below). The file list is generated at configure time with absolute data paths.

**What is compared, and why (2026-10-28).** Rodinia nn's output is the k nearest *records* with their distances (`<record> --> Distance=<d>`; upstream has no check). Until 2026-10-28 only the k distances were compared, so a run that reports the wrong records passed: e.g. each record paired with its neighbour slot's distance (an off-by-one in the record/distance bookkeeping) or a kernel that writes record i+1's distance into slot i both give exactly the golden's 5 distances (max_rel1p 0) and now fail on the identities (and on `topk_record_distances`, 0.28..0.34). The identities are compared as a set: the report order is not part of the output (upstream's CUDA version prints them sorted by its selection, Rodinia's OpenMP nn in slot order), so a nearest-first, record-order or other-tie-order report passes alike, and the rank-4/5 pair of the registered query (two records at the mathematically equal distance sqrt(0.37), 2.6e-6 apart in f32) can come in either order. Exact identities are sound only without a tie at the k-th distance: the registered queries have none (cane4-k5: 0.608 vs 0.707; cane4-all reports every record) and verify.py refuses to validate a tied query (e.g. -r 363: 7.87147 vs 7.87210). Not compared: the distances of the records that are not reported (an implementation intermediate -- a spatial index would not compute them); a record block that holds none of the k nearest is therefore invisible on cane4-k5 and is the probe's job (below). Measured 2026-10-28 (B200, `hpcperf_golden.py run` against scratch references of this spec): legitimate variants -- fmad off, `--use_fast_math`, `hypotf`, f64 distances, `x * rsqrtf(x)`, ranking by squared distance, 32/64/1024 threads per block, `<=` instead of `<` in the selection, an index-tracked `partial_sort` with the opposite tie order, the neighbours reported in record order -- pass both inputs (<= 2.1e-8 on cane4-k5, <= 1.7e-7 on cane4-all); wrong ones fail at least one: the neighbour-slot pairing and the shifted kernel (distances still exact on cane4-k5), a left-out 256-record block (the last, partial one: invisible on cane4-k5, fails cane4-all; one holding the nearest record: fails both), upstream's lost-record swap and a duplicate on an exact distance tie (cane4-all), swapped lat/lng, Manhattan distance and the squared distance reported (both), the last neighbour not selected (cane4-k5; at -r 42764 the one record left is the right one). An f16-rounded distance passes cane4-k5 (7.7e-5 < 1e-4, the tolerance verify.py set) and fails cane4-all (4.9e-4); the tolerance is unchanged.

**Fixes (HPC-Performance-AI; host code only, stdout and captured output byte-identical for the registered input).** Paths are limited to `NN_PATH_CHARS` = 4095 characters (Linux `PATH_MAX` 4096 bytes including the NUL: the longest path `open(2)` accepts at all); a longer path is an error with a message and exit 1, never truncated or overflowed.

1. `.db` paths of the file list (`loadData`): upstream read each with an unbounded `fscanf("%s\n")` into `char dbname[64]`; the configured absolute paths are longer (90 characters in this checkout), a stack overflow that the unmodified build survived by chance and the golden capture's insertion turned into a SIGBUS / SIGSEGV. Now `char dbname[4096]` is read with the field width `%4095s`; a path that fills the field and continues fails ("a .db path in the filelist ... is longer than 4095 characters"); the whitespace skipping of upstream's `\n` directive is kept (blank lines, several paths per line, no final newline, CRLF: same behaviour).
2. The file-list path itself (`parseCommandline`): upstream `strncpy(filename, argv[1], 100)` into `char filename[100]` leaves it without a NUL terminator at >= 100 characters (an agent workspace's build directory, e.g. a 229-character path, crashed with SIGSEGV). Now `char filename[4096]`, filled only after a length check ("the filelist path is longer than 4095 characters").

3. Input handling (2026-10-27): every input error now ends the run with a message on stderr and exit 1 instead of a crash, a silent exit 0 or a silently different query. A valid command line and valid files run exactly as before (stdout, captured output and exit code byte-identical, checked on the registered input and 11 other valid command lines). Upstream behaviour that is now an error:
   * the file list: cannot be opened (upstream: `fopen` unchecked, SIGSEGV in `feof`), cannot be read (a directory), or names no `.db` file (empty / blank; upstream: "error reading filelist" and exit 0); a `.db` file that cannot be opened (upstream: "error opening a db" on stdout, without the name) or read (a directory: upstream looped forever);
   * `.db` records: each line must be the 48 characters + newline of the hurricane_gen format (`fgets(49)` + one `fgetc` assume exactly that; upstream shifted every later record on a shorter / longer / CRLF line and parsed garbage lat/lng) and the last one needs its newline (upstream dropped it silently); no records at all (upstream: a zero-sized grid, SIGFPE);
   * options: a missing value after `-r`, `-lat`, `-lng`, `-p`, `-d` (upstream: SIGSEGV); a value that is not a complete number (`abc`, `5x`, out of range; upstream: `atoi`/`atof` gave 0 or a truncated value), a non-finite `-lat`/`-lng`, `-r` < 1 (upstream: no output, exit 0); an unknown option or an extra positional argument (upstream: ignored, e.g. `filelist 5 30 90` ran k = 10 at 0, 0); an option before the file list; `-p`/`-d` of opposite sign (upstream: usage and exit 0). Options are matched exactly (`-r`, `-lat`, `-lng`, `-p`, `-d`, `-h`/`--help`, `-q`, `-t`, combinable as `-qt`); the values are parsed with `strtol`/`strtod`, which give the same value as `atoi`/`atof` for every well-formed number. `-h`/`--help` prints the usage and exits 0 (upstream: `--help` crashed); `lat`/`lng` default to the documented 0 (upstream: uninitialized);
   * CUDA: a failed device query (before the ROI), device allocation or upload (checked where they occur, inside the ROI), any error of the kernel launch, the synchronization or the copy back (unchecked inside the ROI as upstream; checked once after it: `cudaGetLastError`, since 2026-11-24 the standard `cudaDeviceSynchronize` + `cudaGetLastError` check), and a failed host `malloc`.

   Tested 2026-10-27 (45 cases; release and ASan builds): every case above gives its error and exit 1; ASan (host code, `-fsanitize=address`): no report in any case, against 9 reports (SEGV / FPE) and one hang at HEAD.
4. The k-nearest selection (`findLowest`, inside the ROI, now `cuda/impl/default.cu`; 2026-10-28): upstream swapped the records through a pointer to `records[i]` taken before `records[i]` was overwritten (`tempRec = &records[i]; records[i] = records[minLoc]; records[minLoc] = *tempRec;`), so `records[minLoc]` got its own value back and the record that sat at position i was lost while its distance moved to `minLoc`. Once a lost record belongs to the k nearest, the run prints a duplicate of an earlier record with the lost record's distance: on the registered data and query correct up to -r 363, one duplicate at -r 364, only 21447 distinct records at -r 42764; the distances were always right, so the distance-only check never saw it. Now a swap by value. The registered input (-r 5) prints and captures byte-identical output (and so does every -r <= 363); ROI 420.5 us vs 421.8 us before (median of 15 interleaved runs, B200).

```bash
ctest --test-dir build/nearest_neighbor/cuda --output-on-failure   # golden run of the registry's default input
python3 tools/golden/hpcperf_golden.py run level1/nearest_neighbor [<input_id>]   # the same for any registered input
```

**Correctness probe (`cane4-all`).** With -r 5 the check sees 5 of the 42764 records, so a record block left out of the search (the last, partial 256-record block, or any block without one of the 5 nearest), a record dropped or duplicated on an exact distance tie, or a selection that loses records only once k is large (upstream's swap above) leave the registered output unchanged. The registry's correctness-probe input (`inputs.yaml` `purpose: correctness-probe`: never timed, never the default) runs the same files and query with upstream's `-r 42764` (every record: the full ranking) under the same spec: every record must be reported once (`topk_records`), each with its own distance (`topk_record_distances`), and the sorted distances must match (`topk_distances`). ctest `nearest_neighbor_probe` runs it against its frozen reference (~3 s; the selection is O(k n) on the host).

**Correctness switch.** The binary has no built-in CPU check (nothing to skip, so it prints no `SKIP_VERIFY`); its CPU reference is `verify.py`, which a plain run, ctest, `tools/inputs` and `tools/timing` never run and nothing falls back to. `tools/golden/hpcperf_golden.py make` runs it once, offline (`HPCPERF_CPU_REFERENCE=1`, `HPCPERF_GOLDEN_DUMP`), to validate the golden reference; verify.py then also captures its CPU reference arrays (`topk_distances.cpu`, `topk_record_distances.cpu`, same orders) so make can measure d0. `HPCPERF_GOLDEN_DUMP=<dir>` makes the binary capture its output. See [tools/golden/README.md](../../tools/golden/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/nn_cuda.cu`: before `HPCPERF_ROI_BEGIN_SYNC` the command line, the records loaded from the file list (`loadData`) or generated (`--gen`, `genData`, 2026-11-24), the input-independent device queries of upstream's scaling calculation (`cudaGetDeviceProperties`, `cudaMemGetInfo`), the poisoned distance fields and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the limits derived from those queries, the input-size check and the launch geometry, the host and device allocations, the upload of the locations, the `euclid` kernel, the copy-back of all distances and the host k-nearest selection (`findLowest`). No excludes. After `HPCPERF_ROI_END_SYNC`: the device-error check (a kernel or copy error exits 1), `impl_release()` (host and device frees), the golden capture of the three outputs, the printed records, clean-up. Not pure insertions: the two device queries were moved from inside the ROI to before it (2026-11-24, unchanged calls; only their position), and the split above. The fixes above are host code (the selection fix inside the ROI). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 377 (3 source files, cuda/ + common/: driver `nn_cuda.cu` 267, `impl/impl.h` 30, `impl/default.cu` 80; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: - (pending)
