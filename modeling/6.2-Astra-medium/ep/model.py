#!/usr/bin/env python3
"""Elapsed seconds for the single-GPU ep_cuda ROI (all paths below in level1/ep).

CMakeLists.txt builds cuda/main.cu with cuda/impl/default.cu. inputs.yaml
registers one run per class. inputs/npbparams.{A,C}.hpp and cuda/npbparams.hpp
give M=28,32 and 30 respectively. cuda/impl/impl.h defines NQ. All three
headers specify 32 threads/block, assumed supported by the selected device.
main brackets impl_run with HPCPERF_ROI_BEGIN_SYNC/END_SYNC after device
selection, context creation and output poisoning. Error checks, impl_release,
verification and c_print_results are outside. The common NPB timers do not
supply this time.

Rates below are illustrative calibration inputs, in decimal giga-units. Use
sustained rates for the compiled instruction mix, including dependency stalls,
conversion, integer indexing, branch divergence and compiler contraction.
The basic arithmetic rate counts source adds/subtracts/multiplies (FMA=2).
The transform rate covers one log, division and sqrt together per accepted
pair. These compute service demands are added, assuming no pipeline overlap
credit between them. A roofline max allows arithmetic and private-array
memory service to overlap across warps. The small atomic epilogue is serial
with each thread's loop and modeled as a separate phase.

Increasing M by two quadruples pairs and blocks. Small grids can underfill
the GPU; beyond saturation time scales roughly with pairs, dominated by the
larger of math time and uncached array traffic time. Fixed API costs and the
host reduction are added to both. Calibrate saturation and math rates for
this one-warp block shape, local traffic fractions from compiler/cache
behavior, and the atomic rate for 32 lanes updating the same block counter.
"""

import argparse
import json
import math


CLASSES = {"class-a": 28, "class-b": 30, "class-c": 32}
MK, BATCH, BLOCK, NQ, DOUBLE = 16, 128, 32, 10, 8
GIGA, MICRO = 1e9, 1e-6


def kernel_seconds(m, h):
    """gpu_kernel, randlc_device and vranlc_device in cuda/impl/default.cu."""
    bits = m - MK
    threads = 1 << bits
    blocks = threads // BLOCK  # exact for every registered class
    pairs = 1 << m
    accepted = h.acceptance * pairs  # uniform square, inscribed unit disk
    # For kk=0..2^bits-1 there are bits*threads/2 set bits (multiplies).
    # A k-bit nonzero kk also needs k-1 squarings. kk=0 needs neither.
    skips = bits * threads // 2 + sum((k - 1) * 2**(k - 1)
                                       for k in range(1, bits + 1))
    # Per uniform: split x (3 ops), cross products (3), reduce (1+2),
    # combine (3), reduce (1+2), normalize (1); three truncations.
    # Skip randlc additionally splits a (3), omits unused normalization.
    # vranlc splits constant A once per 256 uniforms in source; assume
    # compiler folds this split and R23/T23/R46/T46. Each pair costs
    # 4 affine-map + 3 radius ops. Accepted path: 3 multiplies and 3 adds
    # plus the separately priced log/div/sqrt; abs/max/bin cast in rates.
    basic_ops = 18 * skips + 16 * (2 * pairs) + 7 * pairs + 6 * accepted
    compute = basic_ops / (h.fp64_gops * GIGA)
    compute += accepted / (h.transform_gpairs * GIGA)

    # x_local[2*BATCH] is written then read once per batch. q_local has
    # NQ zero stores, one read/modify/write per acceptance, NQ final reads.
    # Register promotion and caches can remove most off-chip transactions.
    batches = pairs // BATCH
    array_bytes = h.x_fraction * batches * 2 * BATCH * 2 * DOUBLE
    array_bytes += h.q_fraction * (2 * accepted + 2 * NQ * threads) * DOUBLE
    # Every live thread emits NQ+2 atomic adds, not one per block. 16
    # logical bytes per double RMW; contention/cache/CAS retries are
    # absorbed by the effective atomic throughput (common/npb-CPP.hpp).
    atomic = threads * (NQ + 2) / (h.atomic_gadds * GIGA)
    fill = min(1.0, blocks / h.saturation_blocks)
    return (max(compute, array_bytes / (h.device_gbs * GIGA)) + atomic) / fill


def predict_seconds(m, h):
    """Sum the ordered impl_run stages. There is no H2D input array."""
    blocks = (1 << (m - MK)) // BLOCK
    values = blocks * (NQ + 2)
    size = values * DOUBLE  # q: 10 doubles/block; sx,sy: one each
    # MK+1 dependent host calls to randlc (common/c_randdp.cpp).
    seed = (MK + 1) * h.host_randlc_ns * 1e-9
    allocations = 3 * (h.malloc_us + h.cuda_malloc_us) * MICRO
    zero = 3 * h.memset_us * MICRO + size / (h.device_gbs * GIGA)
    # Same-stream memsets precede the one launch. First blocking
    # cudaMemcpy waits for the kernel; no second charge for that wait.
    # Small API latencies approximate exposed startup after any enqueue
    # overlap. D2H bandwidth includes pageable-host staging/first touch.
    copies = 3 * h.copy_us * MICRO + size / (h.d2h_gbs * GIGA)
    # Host streams the partials, initializes q, retains its small working
    # set in cache, folds gc, and publishes q,sx,sy,gc. Count compulsory
    # input/output bytes; loop/control and cached q updates in add rate.
    reduction = max((values + NQ) / (h.host_gadds * GIGA),
                    (size + (NQ + 3) * DOUBLE) / (h.host_gbs * GIGA))
    return (seed + allocations + zero + h.launch_us * MICRO
            + kernel_seconds(m, h) + copies + reduction + h.residual_us * MICRO)


def main():
    parser = argparse.ArgumentParser(
        description="Predict the ep_cuda ROI using illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=CLASSES, default="class-b")
    parser.add_argument("--variant", choices=["default"], default="default")
    rates = [
        ("fp64-gops", 1500, "saturated basic arithmetic, billion source ops/s"),
        ("transform-gpairs", 15, "saturated log/div/sqrt sequences, billion/s"),
        ("device-gbs", 600, "effective device memory bandwidth, GB/s"),
        ("atomic-gadds", 1, "contended double atomic adds, billion/s"),
        ("saturation-blocks", 512, "concurrent grid blocks needed for full throughput"),
        ("d2h-gbs", 12, "pageable device-to-host bandwidth, GB/s"),
        ("host-gadds", 1, "single-thread reduction, billion additions/s"),
        ("host-gbs", 20, "single-thread host bandwidth, GB/s"),
    ]
    costs = [
        ("host-randlc-ns", 25, "dependent host randlc time, ns/call"),
        ("malloc-us", 1, "host allocation overhead, us/call"),
        ("cuda-malloc-us", 10, "warm-context device allocation overhead, us/call"),
        ("memset-us", 3, "device zero-fill startup, us/call"),
        ("launch-us", 5, "kernel launch overhead, us/launch"),
        ("copy-us", 5, "D2H copy startup, us/call"),
        ("residual-us", 1, "fixed scalar setup and residual ROI sync overhead, us/run"),
    ]
    fractions = [
        ("acceptance", math.pi / 4, "fraction of candidate pairs passing radius test"),
        ("x-fraction", 0.2, "fraction of x_local logical bytes reaching device memory"),
        ("q-fraction", 0.05, "fraction of q_local logical bytes reaching device memory"),
    ]
    for name, default, help_text in rates + costs + fractions:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for group in (rates, costs, fractions):
        for name, _, _ in group:
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value < 0:
                parser.error("--" + name + " must be finite and nonnegative")
            if group is rates and value == 0:
                parser.error("--" + name + " must be positive")
            if group is fractions and value > 1:
                parser.error("--" + name + " must be at most 1")
    seconds = predict_seconds(CLASSES[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed the numeric range of the model")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
