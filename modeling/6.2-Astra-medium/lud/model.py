#!/usr/bin/env python3
"""Predict seconds between the synchronized ROI markers in cuda/lud.cu.

Paths here are relative to level1/lud. CMakeLists.txt builds lud_cuda from
cuda/lud.cu, common/common.c and cuda/impl/default.cu. inputs.yaml registers
one GPU, generated square FP32 matrices (-s n -v), and s2048 as the default.
common/common.c:create_matrix, optional matrix_duplicate, result initialization
and context creation precede the ROI. The error check, impl_release (cudaFree),
capture and optional lud_verify follow it. Only impl_run(Input, Output) is timed.
There is no pivot search, early exit or value-dependent iteration count.

Calibration: all CLI hardware defaults are illustrative assumptions. Use
effective FP32 rates for ordinary CUDA cores, effective bandwidth per requested
global byte (including the effects of cache reuse and transaction overhead),
and end-to-end copy rates for malloc-backed host buffers, including staging.
Use dependent-instruction and block-barrier latency for the single-block floor.
Allocation latency should represent a warm context at the selected size.
Host issue time includes loop control, dim3 construction and CUDA API work.

For q=n/16 tiles per dimension, the host issues 3q-2 kernels and transfers
8n^2 bytes. Internal blocks dominate large n (sum of trailing grid squares).
Their arithmetic intensity is (2b+1)/16 FLOP per requested byte. With a full
grid, bandwidth limits this stage when effective FLOP/s divided by byte/s
exceeds that intensity, subject also to the dependency floor. The diagonal
uses a single block at every size. Shrinking grids expose dependencies and
underutilization. Host issue, startup and copy time carry more relative weight
at small n. The model assumes an uncontended GPU and a host submission queue
large enough to keep the stream supplied.
"""

import argparse
import json
import math
from typing import NamedTuple


INPUTS = {"s2048": 2048, "s4096": 4096, "s8192": 8192}
B = 16  # BLOCK_SIZE in the registered build, elements per tile edge


class Block(NamedTuple):
    flops: int        # scalar adds and multiplies (FMA counts as two)
    divisions: int    # scalar FP32 divides, costed separately
    global_bytes: int
    chained_ops: int  # approximate serial FMA/add steps on a critical path
    chained_divs: int
    barriers: int     # block-wide __syncthreads calls


def launches(n):
    """Yield (block count, work per block) in cudastream order from lud_cuda."""
    b = B
    # lud_diagonal: b-1-i lanes do i lower and i+1 upper multiply-subtracts
    # per pivot, with one lower divide. Load entire tile and store rows 1..b-1.
    steps = range(b - 1)
    diagonal = Block(2 * sum((b - 1 - i) * (2*i + 1) for i in steps),
                     b*(b-1)//2, 4*(2*b*b-b), (b-1)**2, b-1, 2*b-1)
    # lud_perimeter: two groups of b lanes, each with triangular inner
    # loops. The column solve divides b times per lane. Load three tiles,
    # store the column and all but row zero of the row tile. The two paths
    # share a warp; approximate their divergent instruction streams as serial.
    perimeter = Block(2*b*b*(b-1), b*b, 4*(5*b*b-b), b*(b-1), b, 2)
    # lud_internal: b^2 lanes, b FMAs and a final subtract per lane.
    # Load two shared tiles once per block and read/overwrite one output tile.
    internal = Block(b*b*(2*b+1), 0, 16*b*b, b+1, 0, 1)
    for trailing in range(n//b - 1, 0, -1):
        yield 1, diagonal
        yield trailing, perimeter
        yield trailing**2, internal
    yield 1, diagonal


def kernel_seconds(blocks, work, hw):
    """Roofline with one independent block latency floor per launch.

    Scale aggregate rates linearly with the number of occupied SMs until
    every SM has a block. Effective rates absorb shared-memory instructions,
    occupancy, warp lane utilization and scheduling at saturation. For small
    grids the dependency floor approximates register/shared-memory recurrences
    and barriers. Memory and arithmetic service may overlap. The floor is
    concurrent across blocks, not a barrier between blocks.
    """
    active = min(1.0, blocks / hw.sms)
    compute = work.flops / (hw.fp32_tflops * 1e12)
    compute += work.divisions / (hw.div_gops * 1e9)
    memory = work.global_bytes / (hw.global_gbs * 1e9)
    chain = (work.chained_ops * hw.op_ns + work.chained_divs * hw.div_ns
             + work.barriers * hw.barrier_ns) * 1e-9
    return hw.start_us * 1e-6 + max(blocks * max(compute, memory) / active, chain)


def predict_seconds(n, hw):
    """impl_run allocates 4*n*n bytes, uploads, factors, then downloads.

    Treat bulk upload as complete before host submissions (pageable H2D may
    in practice return after staging). All kernels use the same default stream.
    Each starts once both its host enqueue and the preceding kernel finish.
    D2H waits for the final diagonal and returns with host factors ready.
    """
    size = 4*n*n
    copies = (size / hw.h2d_gbs + size / hw.d2h_gbs) * 1e-9
    host = device = 0.0
    for blocks, work in launches(n):
        host += hw.issue_us * 1e-6
        device = max(host, device) + kernel_seconds(blocks, work, hw)
    return (hw.alloc_us + 2*hw.copy_us) * 1e-6 + copies + device


def main():
    parser = argparse.ArgumentParser(
        description="CUDA lud ROI prediction. All hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="s2048", help="registered matrix")
    parser.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    parser.add_argument("--sms", type=int, default=80, help="streaming multiprocessor count")
    rates = [
        ("fp32-tflops", 10., "effective FP32 add/multiply throughput [TFLOP/s]"),
        ("div-gops", 200., "effective FP32 division throughput [Gdiv/s]"),
        ("global-gbs", 600., "effective global-memory throughput [GB/s]"),
        ("h2d-gbs", 16., "host-to-device payload bandwidth [GB/s]"),
        ("d2h-gbs", 16., "device-to-host payload bandwidth [GB/s]"),
    ]
    latencies = [
        ("alloc-us", 20., "one device allocation [us]"),
        ("copy-us", 4., "fixed API/setup overhead per transfer [us]"),
        ("issue-us", 4., "host work per kernel submission [us]"),
        ("start-us", 2., "device dispatch overhead per kernel [us]"),
        ("op-ns", 4., "dependent FP32 arithmetic step [ns]"),
        ("div-ns", 20., "dependent FP32 division [ns]"),
        ("barrier-ns", 20., "block barrier [ns]"),
    ]
    for name, default, help_text in rates + latencies:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    hw = parser.parse_args()
    if hw.sms < 1:
        parser.error("--sms must be positive")
    for name, _, _ in rates + latencies:
        value = getattr(hw, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " must be finite and nonnegative")
    for name, _, _ in rates:
        if getattr(hw, name.replace("-", "_")) == 0:
            parser.error("--" + name + " must be positive")
    seconds = predict_seconds(INPUTS[hw.input], hw)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware parameters give an unrepresentable elapsed time")
    print(json.dumps(dict(input=hw.input, variant=hw.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
