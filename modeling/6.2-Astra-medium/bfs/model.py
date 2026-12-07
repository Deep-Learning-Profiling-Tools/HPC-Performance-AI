#!/usr/bin/env python3
"""Analytical elapsed seconds for the registered single-GPU Rodinia BFS.

Evidence paths below are relative to level1/bfs. CMakeLists.txt builds bfs_cuda
from cuda/bfs.cu and cuda/impl/default.cu. BFSGraph brackets impl_run with
HPCPERF_ROI_BEGIN_SYNC/END_SYNC. Graph generation, host input preparation,
output poisoning and cudaFree(0) precede it. Error checking, impl_release,
golden capture and result printing follow it. The final blocking copy delivers
the timed result. Any residual marker overhead is assumed negligible.

Constants come from inputs.yaml (all --gen N 1, source 0). In impl/impl.h
under cuda/, Node has two 4-byte ints. Device footprint F includes 8N bytes
of nodes, 4E bytes of directed edge entries, three N-byte masks, 4N bytes of
costs and one byte of stop flag. cuda/hpcperf_graphgen.h inserts the reverse
of each generated edge, including loops and parallel edges.

Times are estimates. Calibrate copy bandwidth with pageable host buffers and
copy latency with small synchronous transfers. Use warm-context allocation
and exposed launch overheads. Effective GPU bandwidth applies to logical
requested bytes and can absorb caching, scattered transactions and writes
to the shared flag. Effective integer/control throughput absorbs divergence.
These rates can change with frontier density and cache fit. We aggregate work
across levels within each kernel, approximating its limiting resource as
constant. Small graphs expose allocation, launch and flag round-trip latency.
As N grows, full-array scans scale as N times the level count, while average
degree stays near six and bulk transfers scale linearly. Slow host links can
dominate even on a fast GPU. The larger roofline term limits each kernel.
"""

import argparse
import json
import math


# Input ID -> (number of vertices N, allocated device bytes F).
INPUTS = {
    "graphgen196608-s1": (196608, 7667417),
    "graphgen1572864-s1": (1572864, 61347321),
    "graphgen6291456-s1": (6291456, 245367393),
}
DEFAULT_INPUT = "graphgen1572864-s1"


def traversal(n, edges, args):
    """Estimate reached vertices R, examined entries A, discovery writes W, steps K.

    R is the size of the source component. Use its expected proportional edge
    share if partially reachable. On an undirected graph every cross-level edge
    succeeds once, in the forward direction; same-level edges never succeed.
    Thus R-1 <= W <= A/2. Kernel2 delays setting visited until after expansion,
    so W can exceed the number of new vertices. The multiplier models this.
    K = source eccentricity + 1, including the last nonempty expansion. The
    default depth is a tree-growth heuristic using mean degree minus one for
    non-parent branching. Collisions and the sparse tail affect actual depth;
    --steps accepts out.k from an independent calibration.
    """
    reached = max(1, round(n * args.reached_fraction))
    examined = edges * reached / n
    writes = min(examined / 2, (reached - 1) * args.parents)
    depth = math.ceil(math.log(reached, edges / n - 1))
    steps = args.steps if args.steps is not None else min(reached, 1 + depth)
    if not (1 if reached == 1 else 2) <= steps <= reached:
        raise ValueError("steps incompatible with the number of reached vertices")
    return reached, examined, writes, steps


def kernel_seconds(n, reached, examined, writes, steps, args):
    """Return the sum of Kernel and Kernel2 rooflines (launch time separate).

    cuda/impl/kernel.cu: each level reads N frontier bytes. Per reached
    vertex, clear its mask and load its 8-byte Node (loop bounds reused).
    Per examined edge, read 4-byte ID and visited byte. Each success reads
    parent cost, writes child cost and sets update byte (9 requested bytes).
    cuda/impl/kernel2.cu: scan N update bytes per level, then four bool
    stores per unique new vertex, R-1 across the traversal.

    Source-level operation proxy, not a compiled instruction count: each
    launched lane forms tid (multiply/add), compares bound and tests mask
    (all registered grids are exact multiples of 512). Expansion adds a
    row-end addition and terminal loop test per active row, an increment,
    loop test and visited predicate per entry, and a cost addition per success.
    Kernel2's conditional body only stores. Load/store work uses the byte roof.
    """
    threads = min(n, 512)
    lanes = ((n + threads - 1) // threads) * threads
    scan_ops = steps * (3 * lanes + n)
    expand_ops = scan_ops + 2 * reached + 3 * examined + writes
    expand_bytes = n * steps + 9 * reached + 5 * examined + 9 * writes
    promote_bytes = n * steps + 4 * (reached - 1)
    bandwidth = args.gpu_gbs * 1e9
    throughput = args.gpu_gops * 1e9
    return (max(expand_bytes / bandwidth, expand_ops / throughput)
            + max(promote_bytes / bandwidth, scan_ops / throughput))


def predict(args):
    n, footprint = INPUTS[args.input]
    edges = (footprint - 15 * n - 1) // 4
    reached, examined, writes, steps = traversal(n, edges, args)
    # cuda/impl/default.cu: one host malloc, N int stores of -1 and source=0.
    host = args.host_alloc_us * 1e-6 + (4 * n + 4) / (args.host_gbs * 1e9)
    # Seven cudaMalloc calls. Six bulk uploads, one bulk download. Each
    # do/while pass adds one byte in each direction and two kernel launches.
    # Default stream orders the kernels; blocking D2H stop gates host control.
    # Sum serialized stages, treating API costs as exposed overhead only.
    upload = (15 * n + 4 * edges + steps) / (args.h2d_gbs * 1e9)
    download = (4 * n + steps) / (args.d2h_gbs * 1e9)
    overhead_us = (7 * args.device_alloc_us + (7 + 2 * steps) * args.copy_us
                   + steps * (2 * args.launch_us + args.host_step_us))
    kernels = kernel_seconds(n, reached, examined, writes, steps, args)
    return host + upload + download + overhead_us * 1e-6 + kernels


def main():
    parser = argparse.ArgumentParser(
        description="Predict BFS ROI seconds. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT)
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="implementation linked into bfs_cuda")
    parser.add_argument("--steps", type=int, help="frontier passes including terminal pass")
    params = [
        ("reached-fraction", 1., "fraction of vertices reachable from source 0"),
        ("parents", 1.5, "successful incoming edge entries per newly reached vertex"),
        ("gpu-gbs", 150., "effective device bandwidth, decimal GB/s"),
        ("gpu-gops", 500., "effective integer/control rate, billion operations/s"),
        ("host-gbs", 20., "host cost initialization store bandwidth, GB/s"),
        ("h2d-gbs", 16., "host-to-device effective payload bandwidth, GB/s"),
        ("d2h-gbs", 16., "device-to-host effective payload bandwidth, GB/s"),
        ("device-alloc-us", 12., "microseconds per cudaMalloc"),
        ("host-alloc-us", 1., "microseconds per host malloc"),
        ("copy-us", 4., "fixed microseconds per cudaMemcpy"),
        ("launch-us", 3., "exposed microseconds per kernel launch"),
        ("host-step-us", 0.1, "microseconds for host stop reset, increment and loop control"),
    ]
    for name, default, help_text in params:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in params:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (value == 0 and not name.endswith("-us")):
            parser.error("invalid value for --" + name)
    if args.reached_fraction > 1 or args.parents < 1:
        parser.error("reached fraction must be at most one and parents at least one")
    try:
        seconds = predict(args)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("parameters exceed the numerical range of the model")
    except (ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps({"input": args.input, "variant": args.variant, "predicted_seconds": seconds}))


if __name__ == "__main__":
    main()
