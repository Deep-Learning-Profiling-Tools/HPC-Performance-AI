#!/usr/bin/env python3
"""Wall-time model of the single-GPU cg_cuda target.

Evidence paths are relative to level1/cg. CMakeLists.txt links cuda/main.cu
and cuda/impl/default.cu with the common RNG, timers and reporting sources.
main brackets impl_run with HPCPERF_ROI_BEGIN_SYNC and HPCPERF_ROI_END_SYNC.
makea, column rebasing, device selection, cudaFree(0), and output allocation
precede entry. The final sync drains kernel eleven. Error checks, release,
verification and printing follow exit. The common NPB timers do not time this
region. The five host vectors have static storage or pre-main allocations.

Times are seconds. Rates are effective sustained rates in decimal units.
Use small-copy latency and pageable transfer bandwidth for the link, exposed
launch overhead for the default stream, single-thread rates for host sums, and
effective kernel bandwidth at the working-set size of interest. The kernel
roofline overlaps FP64 execution with memory service. Cache reuse, transaction
amplification, barriers, block scheduling and irregular row lengths affect the
effective rates. Shared-memory tree arithmetic is counted explicitly. Kernel
arguments and host wrapper bookkeeping are folded into call latencies.

At small n the repeated launches and blocking reductions can dominate. Their
fixed cost per solve is independent of n. Sparse traffic grows roughly as
n*NONZER**2 and is paid 26 times per solve; it dominates as its service time
exceeds the vector and latency terms. A cache-resident matrix can sustain a
higher effective bandwidth. The compute limit applies when FLOP/byte exceeds
the specified FP64-to-bandwidth ratio. Increasing NITER amortizes setup only.
"""
import argparse
import json
import math
from typing import NamedTuple


class Workload(NamedTuple):
    n: int          # NA, rows and vector elements
    nonzer: int     # sampled positions per generating vector
    iterations: int  # NITER, inverse-power iterations
    shift: float    # dimensionless spectral shift
    rcond: float    # dimensionless reciprocal condition parameter


# inputs.yaml and inputs/npbparams.{W,A}.hpp, cuda/npbparams.hpp (B).
# SHIFT and RCOND affect values; loop bounds are fixed for each class.
INPUTS = {
    "class-w": Workload(7000, 8, 15, 12.0, 0.1),
    "class-a": Workload(14000, 11, 15, 20.0, 0.1),
    "class-b": Workload(75000, 13, 75, 60.0, 0.1),
}
GIGA = 1e9
US = 1e-6


def estimated_nnz(w):
    """main.cu makea/sprnvc/vecset/sparse. Each of n supports contains its
    own index and k distinct random indices. Its outer product covers pairs
    in that support; sparse coalesces repeated pairs. For ordered i != j,
    each of the two endpoint supports misses the pair with probability 1-k/n.
    Each other support misses with probability 1-k(k-1)/(n(n-1)).
    Assume independent uniform samples across supports for this expectation.
    All n diagonal entries exist. --nnz accepts the actual rowstr[n].
    """
    n, k = w.n, w.nonzer
    log_miss = (2 * math.log1p(-k / n)
                + (n - 2) * math.log1p(-k * (k - 1) / (n * (n - 1))))
    return n + n * (n - 1) * -math.expm1(log_miss)


def setup_seconds(w, h):
    """setup_gpu uses 17 cudaMalloc: 3 CSR arrays, 5 vectors, 7 doubles,
    2 scratch arrays of ceil(n/warpSize) doubles (warpSize=32). Two mallocs
    reserve matching host scratch. Charge average allocation latency; the
    scratch arrays and scalar slots require no upload. Host initialization
    writes n+1 x values and n values in each of p,q,r,z.
    """
    n = w.n
    capacity = n * (w.nonzer + 1)**2  # NZ in cuda/impl/impl.h
    upload = 12 * capacity + 4 * (n + 1) + 40 * (n + 2)
    return (8 * (5 * n + 1) / GIGA / h.host_gbs
            + (17 * h.device_alloc_us + 2 * h.host_alloc_us + 8 * h.copy_us) * US
            + upload / GIGA / h.h2d_gbs)


def kernel_seconds(flops, nbytes, h):
    return h.launch_us * US + max(flops / GIGA / h.fp64_gflops,
                                  nbytes / GIGA / h.device_gbs)


def reduction(n, threads, vector_reads, element_ops, h):
    """K2/4/6/9/10: element expression, then shared halving tree.
    All lanes initialize scratch; out-of-range lanes return. In a partial
    block each level executes min(valid lanes, stride) additions. A block
    stores one double. Return GPU time and the number of host partials.
    """
    full, tail = divmod(n, threads)
    blocks = full + bool(tail)
    adds = full * (threads - 1)
    stride = threads // 2
    while stride:
        adds += min(stride, tail)
        stride //= 2
    return kernel_seconds(n * element_ops + adds, 8 * (n * vector_reads + blocks), h), blocks


def finish_reduction(blocks, arrays, h):
    """Blocking cudaMemcpy for each array then sequential host sums from 0."""
    partials = blocks * arrays
    return (arrays * h.copy_us * US + 8 * partials / GIGA / h.d2h_gbs
            + max(8 * partials / GIGA / h.host_gbs, partials / GIGA / h.host_gadds))


def iteration_seconds(w, nnz, h):
    """conj_grad_gpu and impl_run in cuda/impl/default.cu. All grids use the
    default stream. Blocking copies impose host dependencies and include the
    completion wait via the preceding device time. Sum exposed costs in order.
    Per outer iteration: 2 + 25*6 + 5 = 157 launches, 54 D2H transfers.
    """
    n = w.n
    # All three headers specify K1..11 widths of
    # 1024,256,64,256,64,256,512,64,512,256,512. setup_gpu substitutes
    # warpSize for widths above the device limit. Vector grids use ceil(n/t);
    # valid element counts determine their traffic irrespective of padding.
    def width(requested):
        return requested if requested <= h.max_threads_per_block else 32

    def dot(reads, ops, threads):
        gpu, blocks = reduction(n, width(threads), reads, ops, h)
        return gpu + finish_reduction(blocks, 1, h)

    # K3/K8: one block per row. Count two broadcast int row bounds and
    # one double store per row, 4B index + 8B value + 8B gathered operand
    # per entry. Effective sparse bandwidth accounts for gather locality.
    # Per entry one multiply and add, then t-1 tree adds per row.
    spmv = h.launch_us * US + max(
        (2 * nnz + n * (width(64) - 1)) / GIGA / h.fp64_gflops,
        (20 * nnz + 16 * n) / GIGA / h.sparse_gbs)
    start = kernel_seconds(0, 40 * n, h) + dot(1, 1, 256)  # K1, K2
    axpy = kernel_seconds(2 * n, 24 * n, h)  # two reads and one store
    scalar = h.scalar_ns * 1e-9  # average exposed host div/sqrt/add time
    step = (spmv + dot(2, 1, 256) + scalar  # K3, K4, alpha
            + 2 * axpy + dot(1, 1, 256) + scalar + axpy)  # K5a,b, K6, beta, K7
    residual = spmv + dot(2, 2, 512) + scalar  # K8, K9, sqrt
    xz, blocks = reduction(n, width(256), 2, 1, h)
    zz, _ = reduction(n, width(256), 1, 1, h)
    # Both K10 launches precede both copies and the dual host sum. Then
    # sqrt, two divisions and SHIFT addition, two output stores, K11 scale.
    normalize = (xz + zz + finish_reduction(blocks, 2, h) + 4 * scalar
                 + 16 / GIGA / h.host_gbs + kernel_seconds(n, 16 * n, h))
    return start + 25 * step + residual + normalize


def predicted_seconds(w, nnz, h):
    return setup_seconds(w, h) + w.iterations * iteration_seconds(w, nnz, h) + h.sync_us * US


def main():
    parser = argparse.ArgumentParser(
        description="CG CUDA ROI model. Hardware defaults are illustrative, uncalibrated assumptions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="class-b", help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default", help="cg_cuda implementation")
    parser.add_argument("--nnz", type=int, help="compacted CSR entry count (default uses pair occupancy)")
    parser.add_argument("--max-threads-per-block", type=int, default=1024,
                        help="CUDA launch limit in threads per block (warp width 32)")
    rates = [
        ("fp64-gflops", 5000, "effective GPU FP64 GFLOP/s"),
        ("device-gbs", 600, "effective GPU vector bandwidth in GB/s"),
        ("sparse-gbs", 300, "effective SpMV logical bandwidth in GB/s"),
        ("host-gbs", 20, "single-thread host bandwidth in GB/s"),
        ("host-gadds", 0.5, "host reduction throughput in billion additions/s"),
        ("h2d-gbs", 12, "pageable upload GB/s"),
        ("d2h-gbs", 12, "pageable readback GB/s"),
    ]
    costs = [
        ("launch-us", 4, "exposed launch overhead in microseconds/kernel"),
        ("copy-us", 5, "fixed copy overhead in microseconds/call"),
        ("device-alloc-us", 10, "average cudaMalloc microseconds/call"),
        ("host-alloc-us", 1, "average malloc microseconds/call"),
        ("scalar-ns", 5, "host scalar arithmetic nanoseconds/operation"),
        ("sync-us", 3, "final ROI synchronization overhead in microseconds"),
    ]
    for name, default, help_text in rates + costs:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    h = parser.parse_args()
    for name, _, _ in rates + costs:
        value = getattr(h, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " must be finite and nonnegative")
    for name, _, _ in rates:
        if getattr(h, name.replace("-", "_")) == 0:
            parser.error("--" + name + " must be positive")
    if h.max_threads_per_block < 32:
        parser.error("thread limit must accommodate a CUDA warp of 32 threads")
    w = INPUTS[h.input]
    nnz = h.nnz if h.nnz is not None else estimated_nnz(w)
    if not w.n <= nnz <= w.n * (w.nonzer + 1)**2:
        parser.error("--nnz must lie between NA and NZ for the selected input")
    seconds = predicted_seconds(w, nnz, h)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("prediction is outside the representable time range")
    print(json.dumps(dict(input=h.input, variant=h.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
