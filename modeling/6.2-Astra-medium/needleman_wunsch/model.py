#!/usr/bin/env python3
"""Analytical wall time of one needleman_wunsch_cuda ROI, in seconds.

Evidence paths are relative to level1/needleman_wunsch. CMakeLists.txt links
cuda/needle.cu with cuda/impl/default.cu for BACKEND=CUDA. The latter includes
needle_kernel.cu. Its two kernels are successive phases of the same variant.
inputs.yaml supplies n (residues per sequence), penalty (score units per gap)
and the default input. cuda/impl/needle.h supplies the default tile side B.

cuda/needle.cu::runTest brackets impl_run with HPCPERF_ROI_{BEGIN,END}_SYNC.
Input zeroing, srand(7) sequence generation, result-buffer poisoning and
cudaFree(0) context setup precede it. The device-error check, impl_release,
golden capture and result.txt follow it. The D2H copy drains queued GPU work
before traceback. Marker bookkeeping is assumed negligible.

Calibration: all machine defaults are illustrative assumptions. Use sustained
single-thread host rates, pageable-buffer copy rates (including staging and
destination first touch), warm-context allocation costs and sustained useful
kernel rates for this access pattern. GPU bytes below are requested payload:
cache reuse, uncoalesced west-edge accesses and transaction rounding belong
in the effective bandwidth. Index arithmetic and loop/control instructions
belong in effective throughput. GB and Gop denote decimal billions.

Small n gives narrow grids and relatively high fixed allocation, dispatch and
tile dependency costs. Launch count grows linearly with n. For wider grids,
host reference construction, full-matrix copies and aggregate tile work grow
quadratically. Their relative costs depend on lookup rate, link bandwidth,
GPU saturation width and the limiting GPU resource in each grid.
"""

import argparse
import json
import math


INPUTS = {"n1024-p10": (1024, 10), "n2896-p10": (2896, 10),
          "n5008-p10": (5008, 10)}
B = 16
INT_BYTES = 4
GIGA = 1e9


def host_setup(n, h):
    """Two host mallocs, zero reference edges, fill interior, set gap edges.

    Each of n^2 substitutions reads two symbols, indexes the 24x24 int
    BLOSUM62 table and stores one int. Assume the column symbol is hoisted
    per row, row zero and the table stay cached, and streaming stores cost
    one payload word each. Charge one cold read per distinct sequence word.
    Effective store bandwidth absorbs write allocation and first-touch costs.
    The gap loops generate 2n negated products; approximate boundary handling
    by bandwidth (including strided stores in its calibration).
    """
    edges = INT_BYTES * (2 * n + 1 + 2 * n)
    fill_bytes = INT_BYTES * (n * n + 2 * n)
    host_bps = h.host_gbs * GIGA
    return (2 * h.host_alloc_us * 1e-6 + edges / host_bps
            + max(fill_bytes / host_bps, n * n / (h.lookup_gcells * GIGA)))


def grid_seconds(blocks, h):
    """Device execution of one grid of independent B-thread blocks.

    needle_cuda_shared_{1,2}: each tile loads B^2 refs and 2B+1 halo
    scores, then stores B^2 scores. Those loads populate shared memory;
    recurrence reads 3 neighbors and 1 ref, writes 1 temp, and final
    writeback reads 1 temp per cell. maximum() uses two compare/selects,
    added to one score addition and two penalty subtractions per cell.
    There are three setup barriers and a barrier on each of 2B-1 local
    diagonals. The latter have 1..B..1 active lanes in one partial warp.

    Effective whole-GPU rates assume wide grids of these tiles (thus include
    lane underuse). Approximate available throughput by a linear ramp up
    to saturation_blocks. The critical path floor represents the 31 dependent
    update rounds and 34 barriers of a single tile. max avoids charging
    hidden stalls again when throughput already limits time.
    """
    cells = B * B
    global_bytes = INT_BYTES * (2 * cells + 2 * B + 1)
    shared_bytes = INT_BYTES * (7 * cells + 2 * B + 1)
    work = max(global_bytes / (GIGA * h.gpu_gbs),
               shared_bytes / (GIGA * h.shared_gbs),
               5 * cells / (GIGA * h.gpu_gops))
    utilization = min(1.0, blocks / h.saturation_blocks)
    rounds = 2 * B - 1
    path = (rounds * h.round_ns + (3 + rounds) * h.barrier_ns) * 1e-9
    return max(blocks * work / utilization, path)


def sweeps(n, h):
    """Widths 1..q then q-1..1 give 2q-1 launches and q^2 tiles.

    Default-stream kernels serialize on the device. CPU submission of the
    next launch can overlap the preceding kernel. Model the release time
    of each grid and the time its predecessor finishes independently.
    """
    q = n // B
    submitted = finished = 0.0
    for diagonal in range(1, 2 * q):
        width = min(diagonal, 2 * q - diagonal)
        submitted += h.launch_us * 1e-6
        finished = max(submitted, finished) + grid_seconds(width, h)
    return finished


def traceback(n, h):
    """From (n-1,n-1), d diagonal moves imply 2(n-1)-d total moves.

    trace_diagonal is d/(n-1) for the particular sequences and penalty.
    Each move reads 1..3 predecessor scores and one ref, computes 3
    candidates and 2 maxima, resolves ties, and pushes one int. The
    dependent ns/step includes those accesses and branches. One additional
    step-equivalent approximates the initial push and final count/score.
    """
    moves = (2 - h.trace_diagonal) * (n - 1)
    return (1 + moves) * h.trace_ns * 1e-9


def predict(n, h):
    """impl_run uses two cudaMallocs and three synchronous cudaMemcpy calls.

    Model copies as serial service (no explicit transfer/compute pipeline).
    Each buffer includes the extra row and column. Penalty affects only
    score values and the path parameter, never the full-matrix schedule.
    """
    matrix_bytes = INT_BYTES * (n + 1) ** 2
    transfers = (3 * h.copy_us * 1e-6
                 + 2 * matrix_bytes / (h.h2d_gbs * GIGA)
                 + matrix_bytes / (h.d2h_gbs * GIGA))
    return (host_setup(n, h) + 2 * h.device_alloc_us * 1e-6 + transfers
            + sweeps(n, h) + traceback(n, h))


def positive(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive value")
    return value


def main():
    parser = argparse.ArgumentParser(
        description="Estimate CUDA ROI seconds. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="n2896-p10")
    parser.add_argument("--variant", choices=["default"], default="default")
    for name, default, description in [
        ("host-gbs", 16, "effective single-thread host memory GB/s"),
        ("lookup-gcells", 1, "cached BLOSUM fill throughput, billion cells/s"),
        ("host-alloc-us", 2, "host malloc overhead, us/call"),
        ("device-alloc-us", 25, "device allocation latency, us/call"),
        ("h2d-gbs", 12, "effective host-to-device GB/s"),
        ("d2h-gbs", 12, "effective device-to-host GB/s"),
        ("copy-us", 4, "fixed copy setup latency, us/call"),
        ("launch-us", 4, "CPU submission time, us/kernel"),
        ("gpu-gbs", 500, "saturated GPU global payload GB/s"),
        ("shared-gbs", 2500, "saturated GPU shared payload GB/s"),
        ("gpu-gops", 1000, "saturated GPU useful integer Gop/s"),
        ("saturation-blocks", 240, "grid width for full throughput, blocks"),
        ("round-ns", 12, "dependent shared-memory update latency, ns/round"),
        ("barrier-ns", 10, "block synchronization latency, ns/barrier"),
        ("trace-ns", 25, "effective CPU traceback latency, ns/move"),
    ]:
        parser.add_argument("--" + name, type=positive, default=default, help=description)
    parser.add_argument("--trace-diagonal", type=float, default=0.8,
                        help="diagonal moves divided by n-1, in [0,1]")
    h = parser.parse_args()
    if not 0 <= h.trace_diagonal <= 1:
        parser.error("--trace-diagonal must be in [0,1]")
    n, _penalty = INPUTS[h.input]
    seconds = predict(n, h)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed the numerical range of the model")
    print(json.dumps({"input": h.input, "variant": h.variant, "predicted_seconds": seconds}))


if __name__ == "__main__":
    main()
