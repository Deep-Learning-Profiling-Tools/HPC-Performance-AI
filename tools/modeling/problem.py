#!/usr/bin/env python3
"""The problem block of a model record (tools/modeling/SCHEMA.md): what is known about a registered
Level 1 input before anything is built or run.

    problem.py <benchmark> <input_id>     one JSON object

Fields:
  params          the registry's numeric params, plus for NPB classes (compile-time inputs) the numeric
                  #defines of the npbparams header the class is built with, plus the IS class table
  size_params     the params that set the amount of work (the workload formulas take them)
  repeat_params   the params that only repeat the same work (counts scale linearly with them)
  predictability  params | data | dynamic (SCHEMA.md); a first classification from the algorithm,
                  `predictability_checked: false` until checked against the kernel code and counters
  workload_sha256 sha256 of the registry's workload identity (tools/inputs/hpcperf_inputs.py identity)
  data_stats      for inputs whose work follows from a data file: the counts its header states
                  (pagerank: edges and nodes, the first line of the CSR file), read before any run;
                  bfs: the edge-list length the graph file states (its count line; no traversal -- the
                  frontier passes, the BFS depth + 1, are not computed: owner decision 2026-11-10, a host BFS
                  of the file costs 28 / 289 ms in Python against a 0.5 / 1.3 ms ROI)
Working sets: the registry modules (workloads/<benchmark>.py ARRAYS, reads / writes) since 2026-11-10.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# benchmark: (size params, repeat params, predictability, why)
SPEC = {
    "adam": (["vector_size"], ["time_steps", "repeat"], "params", "elementwise update"),
    "all_pairs_distance": ([], ["iterations"], "params", "fixed compile-time data size"),
    "ao_bench": ([], ["iterations"], "params", "fixed 256x256 image, fixed sample counts"),
    "atomic_reduction": ([], ["repeat"], "params", "fixed compile-time array"),
    "bezier_surface": (["n"], [], "params", "n x n surface points"),
    "bilateral_filter": (["width", "height"], ["repeat"], "params", "fixed stencil per pixel"),
    "binary_search": (["elements"], ["repeat"], "params", "log2(n) probes per key; addresses data-dependent"),
    "bitonic_sort": (["elements"], [], "params", "sorting network: data-independent"),
    "block_scan": (["grid_size"], ["repeat"], "params", "scan per block"),
    "burgers_equation": (["dim_x", "dim_y"], ["steps"], "params", "explicit stencil"),
    "burrows_wheeler_transform": (["string_length"], [], "data", "suffix sorting depends on the text"),
    "channel_shuffle": (["group", "width", "height"], ["repeat"], "params", "permutation copy"),
    "daxpy": (["size"], ["reps"], "params", "streaming"),
    "del_dot_vec_2d": (["size"], ["reps"], "params", "streaming"),
    "energy": (["size"], ["reps"], "params", "streaming"),
    "ep": (["M"], [], "params", "2^M random pairs; acceptance count data-dependent but fixed by the seed"),
    "fdtd_2d": (["size"], ["reps"], "params", "explicit stencil"),
    "ft": (["NX", "NY", "NZ"], ["NITER_DEFAULT"], "params", "3-D FFT"),
    "gaussian_elimination": (["n"], [], "params", "dense elimination, n launches pairs"),
    "histogram": (["width", "height"], ["iterations"], "data", "atomic contention follows the pixel values"),
    "is": (["TOTAL_KEYS_LOG_2", "MAX_KEY_LOG_2"], [], "data", "bucket sizes follow the generated keys"),
    "jacobi_2d": (["size"], ["reps"], "params", "explicit stencil"),
    "ltimes": (["size"], ["reps"], "params", "dense contraction"),
    "mat_mat_shared": (["size"], ["reps"], "params", "dense matrix product"),
    "matvec_3d_stencil": (["size"], ["reps"], "params", "stencil"),
    "murmurhash3": (["keys"], ["repeat"], "params", "hash per key"),
    "nbody": (["particles"], ["steps"], "params", "all pairs, n^2 per step"),
    "pressure": (["size"], ["reps"], "params", "streaming"),
    "floyd_warshall": (["size"], ["reps"], "params", "n^3 relaxations"),
    "lud": (["n"], [], "params", "blocked LU, 2/3 n^3"),
    "srad_v1": (["rows", "cols"], ["iterations"], "params", "stencil with a global reduction per iteration"),
    "pathfinder": (["cols", "rows"], [], "params", "row-by-row dynamic programming"),
    "pagerank": (["nodes", "avg_out_degree"], ["max_iterations"], "data",
                 "edge list from the generator; exactly max_iterations sweeps, no convergence test "
                 "(level1/pagerank/cuda/pr_cuda_benchmark.cu:93)"),
    "mg": (["NX_DEFAULT", "NY_DEFAULT", "NZ_DEFAULT", "LM"], ["NIT_DEFAULT"], "params", "V-cycles"),
    "cg": (["NA", "NONZER"], ["NITER"], "params", "fixed 25 inner CG iterations per outer iteration"),
    # added 2026-11-24 from the registry modules (workloads/<b>.py: the params their formulas take)
    "aes": (["plaintext_mib"], [], "params", "one thread per 16-byte AES block, fixed 14 rounds"),
    "background_subtraction": (["width", "height", "merged"], ["repeat"], "params",
                               "per-pixel update per frame; the still-pixel count (FP64 work) follows the frames "
                               "of the fixed mt19937 seed"),
    "backprop": (["input_layer_size"], [], "params", "one training step; hidden and output layers fixed at 16, 1"),
    "bfs": (["nodes"], [], "dynamic", "frontier passes (BFS depth + 1) decided at run time; edges from the file "
                                     "header (data_stats)"),
    "black_scholes": (["options"], [], "params", "one thread per option; launches serialized by stream polling"),
    "color_histogram": (["pixels"], [], "params", "256 bins; pixels from a fixed seed"),
    "fir": (["block_size"], ["blocks"], "params", "16 taps per sample; one launch and three copies per signal block"),
    "hotspot": (["grid", "pyramid_height"], ["sim_time"], "params", "explicit stencil, ghost-zone (pyramid) blocking"),
    "hotspot_3d": (["grid", "layers"], ["iterations"], "params", "explicit 7-point stencil"),
    "nearest_neighbor": (["db_files", "k"], [], "data", "record count from the data files; k smallest on the host"),
    "needleman_wunsch": (["max_rows"], [], "params", "anti-diagonal tile sweep; the host traceback length "
                                                     "follows the sequences (fixed generator)"),
}
# params a benchmark takes from its code when the input does not set them
DEFAULTS = {"pagerank": {"max_iterations": 500}}   # level1/pagerank/cuda/main.cc:20 (upstream default)
# npbparams #defines that are launch configuration or build bookkeeping, not problem size
NOT_SIZE = re.compile(r"THREADS_PER_BLOCK|GPU|DEBUG|^ONE$|^NDIM\d$|^LT_DEFAULT$")
# NPB IS sizes by class (the CLASS letter selects them inside is.cu; the header carries only the letter)
IS_CLASSES = {"S": (16, 11), "W": (20, 16), "A": (23, 19), "B": (25, 21), "C": (27, 23), "D": (31, 27)}


def registry_entry(bench, input_id):
    import yaml
    with open(os.path.join(REPO, "level1", bench, "inputs.yaml")) as f:
        doc = yaml.safe_load(f)
    for inp in doc["inputs"]:
        if inp["id"] == input_id:
            return inp
    raise SystemExit(f"{bench}/{input_id}: not registered")


def npb_header(bench, inp):
    bc = inp.get("build_config") or {}
    path = bc.get("npbparams", "")
    if not path.endswith(".hpp"):                         # class B: the in-tree default header
        path = f"level1/{bench}/cuda/npbparams.hpp"
    out = {}
    with open(os.path.join(REPO, path)) as f:
        for m in re.finditer(r"^\s*#define\s+(\w+)\s+(-?[\d.]+(?:[eE][-+]?\d+)?)\s*$", f.read(), re.M):
            v = float(m.group(2))
            if not NOT_SIZE.search(m.group(1)):
                out[m.group(1)] = int(v) if v.is_integer() else v
    return path, out


def _arg_file(bench, input_id, flag):
    """The file the registry passes after `flag`, resolved against the run's working directory."""
    import counters
    row = counters.registry_row(bench, input_id)
    argv = row["argv"]
    if flag not in argv:
        return None
    path = argv[argv.index(flag) + 1]
    return path if os.path.isabs(path) else os.path.join(row["cwd"], path)


def _pagerank_stats(bench, input_id):
    path = _arg_file(bench, input_id, "-i")       # level1/pagerank/common/pr_benchmark.cc:65
    with open(path) as f:
        edges, nodes = map(int, f.readline().split()[:2])
    return {"edges": edges, "nodes_in_file": nodes, "file": os.path.relpath(path, REPO)}


def _bfs_stats(bench, input_id):
    """The edge-list length the Rodinia graph file states (level1/bfs/cuda/bfs.cu:97-122): V, then V lines
    "start count", the source, then E. No traversal: the frontier passes (BFS depth + 1) are left dynamic."""
    import counters
    row = counters.registry_row(bench, input_id)
    path = row["argv"][1]
    path = path if os.path.isabs(path) else os.path.join(row["cwd"], path)
    with open(path) as f:
        v = int(f.readline())
        for _ in range(v):
            f.readline()
        tok = f.read(64).split()               # the source line, then E
    return {"edges": int(tok[1]), "file": os.path.relpath(path, REPO)}


DATA_STATS = {"pagerank": _pagerank_stats, "bfs": _bfs_stats}


def workload_sha256(bench, input_id):
    p = subprocess.run([sys.executable, os.path.join(REPO, "tools", "inputs", "hpcperf_inputs.py"), "identity",
                        os.path.join(REPO, "level1", bench), input_id], capture_output=True, text=True)
    if p.returncode != 0:
        return None
    ident = json.loads(p.stdout)
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()


def problem(bench, input_id):
    inp = registry_entry(bench, input_id)
    params = dict(DEFAULTS.get(bench, {}))
    params.update({k: v for k, v in (inp.get("params") or {}).items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)})
    header = None
    if (inp.get("build_config") or {}).get("CLASS"):
        header, hp = npb_header(bench, inp)
        params.update(hp)
        params["CLASS"] = inp["build_config"]["CLASS"]
        if bench == "is":
            params["TOTAL_KEYS_LOG_2"], params["MAX_KEY_LOG_2"] = IS_CLASSES[params["CLASS"]]
    size, rep, pred, why = SPEC.get(bench, (None, None, None, None))
    missing = [k for k in (size or []) + (rep or []) if k not in params]
    stats = DATA_STATS[bench](bench, input_id) if bench in DATA_STATS else None
    return {"benchmark": bench, "input_id": input_id, "workload_sha256": workload_sha256(bench, input_id),
            "params": params, "data_stats": stats, "params_header": header, "size_params": size, "repeat_params": rep,
            "missing_params": missing or None, "predictability": pred, "predictability_reason": why,
            "predictability_checked": False, "runtime_config": inp.get("runtime_config"),
            "input_form": inp.get("input_form", "runtime")}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(problem(*sys.argv[1:])))
