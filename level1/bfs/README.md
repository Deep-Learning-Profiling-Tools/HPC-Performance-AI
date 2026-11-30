# BFS

Breadth-first search over a Rodinia graph file.

## Source

Source suite: Rodinia (cuda/bfs, data/bfs)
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
| `cuda/bfs.cu` | the **driver** (frozen; with `cuda/impl/`): the argument (a graph file, or `--gen <nodes> [seed]`), reading the graph file (or generating the graph) into host arrays (nodes, edges, the frontier flags with the source set), the poisoned result array, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the `Kernel Executed` line, the golden capture of `cost` and result.txt |
| `cuda/hpcperf_graphgen.h` | the driver's graph generator for `--gen` (2026-11-24): a port of Rodinia's `data/bfs/inputGen/graphgen.cpp` with its two random generators (glibc `rand()`, libstdc++ `linear_congruential` + `uniform_int`) implemented explicitly |
| `cuda/impl/impl.h` | the **interface**: `Node`, `Input {graph_nodes, graph_edges, graph_mask, updating_graph_mask, graph_visited, no_of_nodes, edge_list_size, source}`, `Output {cost, k}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `bfs_cuda`): the launch configuration (one thread per node, `MAX_THREADS_PER_BLOCK` = 512, upstream's only one), device allocation, the uploads, the hop-count initialization (`h_cost`: -1, the source 0) and its upload, the frontier loop and the copy-back of the hop counts |
| `cuda/impl/kernel.cu`, `cuda/impl/kernel2.cu` | upstream's two kernels, moved unchanged (byte-identical, `kernel2.cu` keeps its mixed CRLF / LF line endings) |

The driver, `impl.h` and `default.cu` keep upstream's CRLF line endings (the new `hpcperf_graphgen.h` is LF). The progress line `Copied Everything to GPU memory` (printed inside the ROI by upstream) is gone; `Start traversing the tree` is printed before the ROI, `Kernel Executed <k> times` after it from `Output.k` (the number of frontier steps). Kernels, launch configuration and the order of the device calls are upstream's; the SASS of both kernels is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the hop counts are unchanged by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/bfs -B build/bfs/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/bfs/cuda
```

## Run

```bash
cd <run dir> && ./build/bfs/cuda/bfs_cuda level1/bfs/data/graph65536.txt     # writes result.txt to the current directory
cd <run dir> && ./build/bfs/cuda/bfs_cuda --gen 1572864 1                     # the graph of `graphgen 1572864`, seed 1
```

`--gen <nodes> [seed]` (2026-11-24, in place of the file) generates in host memory, before the device context and the
ROI, the graph Rodinia's generator `graphgen <nodes>` (HPC-FAIR/rodinia_3.1@366b283 `data/bfs/inputGen/graphgen.cpp`,
not vendored) writes: per node 2..4 edges to random nodes, each stored in both directions (~6 entries per node; loops
and multiple edges possible, as upstream says). Upstream seeds with `time(NULL)`; here the seed (default 1) seeds both
generators, which are implemented explicitly (glibc's `rand()`, the 64-bit `linear_congruential<ulong, 48271, 0,
ULONG_MAX>` with libstdc++'s `uniform_int`), so the graph is the same on every platform and equals the file of
upstream's graphgen built on x86-64 Linux when `time(NULL)` returns the seed (checked on the CPU against the seeded
upstream source for 20 / 4096 / 65536 / 196608 / 10^6 nodes, 2026-11-24). nodes 20 (graphgen's minimum) ..
268435455 (8 entries per node within the int edge count); an invalid value is exit 2. The file form is unchanged. The
vendored graph4096.txt / graph65536.txt come from an older Rodinia generator (exactly 3 edges per node, no loops), so
no seed reproduces them.

## Inputs (size tiers, 2026-11-24)

The registered performance inputs are three size tiers (`inputs.yaml`; rule: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"), graphs of `graphgen` with seed 1; footprint = 15 nodes + 4 edge entries + 1 bytes of device memory (nodes, three masks, hop counts, edge list, stop flag).

| id | tier | params | footprint MiB |
|---|---|---|--:|
| `graphgen196608-s1` | s | `--gen 196608 1` | 7.3 |
| `graphgen1572864-s1` | m (default) | `--gen 1572864 1` | 58.5 |
| `graphgen6291456-s1` | l | `--gen 6291456 1` | 234.0 |

The default is m: nearest to upstream's run script input graph1MW_6.txt (10^6 nodes, ~37 MiB). The former inputs `graph65536` / `graph4096` (the vendored files) are no longer registered; the files stay for the file form.

## Validation

Correctness = every node's hop count (`h_cost` after the final copy-back, captured as `cost`, i32; the values written to result.txt) byte-identical to the frozen B200 golden reference `reference/<input_id>.json` (rule in `inputs.yaml` `golden:`). The added check `verify.py` (CPU BFS from the graph file, exact comparison with result.txt) validated that reference once and runs only on request (below). Registered inputs: the size tiers above (`--gen`); the vendored graph65536.txt / graph4096.txt and the 64 MB canonical graph1MW_6.txt (not committed) run through the file form. `verify.py` reads a graph file, so it cannot check a `--gen` run as it stands.

```bash
ctest --test-dir build/bfs/cuda --output-on-failure   # golden run of the registry's default input
python3 tools/golden/hpcperf_golden.py run level1/bfs [<input_id>]   # the same for any registered input
```

**Correctness switch.** The binary has no built-in CPU check (nothing to skip, so it prints no `SKIP_VERIFY`); its CPU reference is `verify.py`, which a plain run, ctest, `tools/inputs` and `tools/timing` never run and nothing falls back to. `tools/golden/hpcperf_golden.py make` runs it once, offline (`HPCPERF_CPU_REFERENCE=1`, `HPCPERF_GOLDEN_DUMP`), to validate the golden reference. `HPCPERF_GOLDEN_DUMP=<dir>` makes the binary capture its output. See [tools/golden/README.md](../../tools/golden/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/bfs.cu`: before `HPCPERF_ROI_BEGIN_SYNC` reading the graph file (or, with `--gen`, generating the graph) into host arrays (nodes, edges, frontier flags), the poisoned result array and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocations and uploads, the host hop-count initialization and its upload, the frontier loop (per step: the stop flag uploaded, `Kernel`, `Kernel2`, the stop flag copied back) and the copy-back of the hop counts. No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a failed allocation, launch or copy exits 1), `impl_release()` (host and device frees), the golden capture of `cost`, result.txt -- skipped in a measurement run (`HPCPERF_SKIP_OUTPUT=1`, set by tools/timing and `hpcperf_inputs.py measure`; the file lies outside the ROI and only lengthened the run; ctest and the checks never set it), clean-up. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 229 (5 source files, cuda/ + common/: driver `bfs.cu` 96, `impl/impl.h` 24, `impl/default.cu` 73, `impl/kernel.cu` 21, `impl/kernel2.cu` 15; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: - (pending)
