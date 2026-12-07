#!/usr/bin/env python3
"""Analytical wall time for one all_pairs_distance CUDA ROI, in seconds.

Evidence (paths relative to level1/all_pairs_distance): inputs.yaml registers
the cases below. CMakeLists.txt builds all_pairs_distance_{k1,k2,k3}_cuda
from cuda/main.cu plus the corresponding cuda/impl/k*.cu. cuda/impl/impl.h
fixes the row width. main() brackets impl_run with HPCPERF_ROI_{BEGIN,END}_SYNC.
Host malloc, random input generation, host output poisoning and context setup
precede the ROI. The device-error check, impl_release, capture and CPU check
follow it. No CUDA runtime or input files are needed to evaluate the model.

Calibration: all defaults are illustrative assumptions. Use effective aggregate
rates for the target GPU, host and transfer path. The largest resource time in
kernel_seconds predicts the limiting resource under a steady-state roofline
approximation. It allows concurrent use of different resources by independent
blocks. Dependencies, occupancy, instruction lowering, memory transactions and
scheduling can reduce these rates. Counts describe source work, not SASS.

At fixed row width, pair work, output clearing and download scale as N squared,
upload as N, and fixed API costs per pass are independent of N. Attribute reuse
can change the limiting rate as the N*A byte row set outgrows cache. Adjust the
hit fraction by tier using cache counters if available. k1 can saturate the
same-address atomic path even with cache hits. k2 is sensitive to shared traffic
and barrier throughput, k3 to the throughput of the installed CUB collective.
"""
import argparse
import json
import math


# (N instances, A one-byte attributes per instance, R repetitions)
INPUTS = {
    "n1024-iter1": (1024, 4096, 1),
    "n3616-iter1": (3616, 4096, 1),
    "n6592-iter1": (6592, 4096, 1),
}
THREADS = 128
# Decimal giga = 10**9, microsecond = 10**-6 s. Latencies are exposed
# (non-overlapped) portions including host runtime and submission overhead.
PARAMETERS = (
    ("dram-gbps", 1000, "device memory bandwidth (GB/s)"),
    ("load-gbps", 4000, "aggregate global load path, including cache hits (GB/s)"),
    ("cache-hit", 0.9, "fraction of reusable attribute bytes hitting on chip [0,1]"),
    ("int-gops", 8000, "effective scalar integer source operations (Gop/s)"),
    ("mismatch", 2/3, "off-diagonal mismatch probability [0,1]"),
    ("atomic-gops", 40, "contended int32 atomic adds (Gupdates/s)"),
    ("shared-gbps", 8000, "effective shared memory bandwidth (GB/s)"),
    ("barrier-gblocks", 2, "completed 128-thread block barriers (billions/s)"),
    ("cub-gblocks", 1, "128-thread CUB integer sums (billions of blocks/s)"),
    ("h2d-gbps", 22, "end-to-end pageable host upload (GB/s)"),
    ("d2h-gbps", 22, "end-to-end pageable host download (GB/s)"),
    ("malloc-us", 15, "warm-context device allocation (us/call)"),
    ("copy-us", 4, "fixed memcpy overhead (us/call)"),
    ("clear-us", 3, "fixed memset overhead (us/call)"),
    ("launch-us", 5, "kernel launch incl. host loop and argument setup (us/launch)"),
    ("sync-us", 1, "residual ROI synchronization overhead (us/ROI)"),
)


def kernel_seconds(n, a, variant, h):
    """Single grid (N,N), one 128-thread block per ordered pair incl. diagonal."""
    pairs = n * n
    # Eight steps per thread: i = 4*idx, stride = 4*128. Across a block
    # there are A/4 char4 steps, two 4-byte loads and four XOR tests each.
    steps = pairs * (a // 4)
    reads = 8 * steps
    # Approximate a cold attribute stream per launch: one compulsory read
    # per distinct byte, then misses among repeated requests. Bounds N*A
    # through 2*A*N*N. The upload itself may actually leave rows in cache.
    misses = n * a + (reads - n * a) * (1 - h.cache_hit)
    # One logical inequality per attribute plus conditional count increments.
    # Uniform independent random()%3 values give P(differ) ~2/3 off diagonal,
    # zero on diagonal. Bounds on successful increments: 0..N*(N-1)*A.
    # Predication can make issue cost insensitive to success; int_gops maps
    # these logical operations to time, including addressing/loop control.
    ops = pairs * a + n * (n - 1) * a * h.mismatch
    resources = [reads / (1e9 * h.load_gbps)]
    # Effective compulsory output writeback, assuming coalescing in cache;
    # for k1 also allow one int32 read per pair for the cleared initial value.
    # Each source atomic logically reads/writes 4+4 bytes, but consecutive
    # updates by this block target one word. Atomic service is priced below.
    output_bytes = 4 * pairs
    if variant == "k1":
        # cuda/impl/k1.cu: atomicAdd even for count==0, index N*gx+gy.
        output_bytes += 4 * pairs
        resources.append(steps / (1e9 * h.atomic_gops))
    else:
        # k2/k3: one partial accumulation per step, then one int32 store
        # per block at N*gy+gx. k3 keeps partials in registers.
        ops += steps
        if variant == "k2":
            # cuda/impl/k2.cu: 128 initial writes, one shared RMW per
            # step, (64+32+...+1) two-read/one-write integer additions,
            # one final read. Source-level estimate before register promotion.
            adds = THREADS - 1
            shared = pairs * (4 * THREADS + 12 * adds + 4) + 8 * steps
            ops += pairs * adds
            barriers = pairs * (2 + (THREADS.bit_length() - 1))
            resources.extend((shared / (1e9 * h.shared_gbps),
                              barriers / (1e9 * h.barrier_gblocks)))
        else:
            # cuda/impl/k3.cu: BlockReduce::Sum of 128 ints is logically
            # 127 additions/block. The CUB rate includes these additions,
            # movement via TempStorage/registers and internal synchronization;
            # their implementation-specific counts are absent from the source.
            resources.append(pairs / (1e9 * h.cub_gblocks))
    resources.extend((ops / (1e9 * h.int_gops),
                      (misses + output_bytes) / (1e9 * h.dram_gbps)))
    return max(resources)


def predict(workload, variant, h):
    """cuda/impl/{k1,k2,k3}.cu::impl_run, default-stream critical path.

    The two cudaMalloc calls allocate N*A and 4*N*N bytes. One cudaMemcpy
    in each direction uses malloc-backed host buffers. Directional rates
    include staging and device-side transfer traffic. Each repetition submits
    one cudaMemset and one grid in order, without a per-pass host fence.
    The synchronous download waits for preceding work. Its wait is already
    in the clear/kernel terms. API latency parameters cover residual host
    work, including submissions that cannot be hidden behind queued work.
    """
    n, a, repeats = workload
    matrix = 4 * n * n
    upload = h.copy_us * 1e-6 + n * a / (1e9 * h.h2d_gbps)
    clear = h.clear_us * 1e-6 + matrix / (1e9 * h.dram_gbps)
    launch = h.launch_us * 1e-6 + kernel_seconds(n, a, variant, h)
    download = h.copy_us * 1e-6 + matrix / (1e9 * h.d2h_gbps)
    return ((2 * h.malloc_us + h.sync_us) * 1e-6 + upload
            + repeats * (clear + launch) + download)


def main():
    parser = argparse.ArgumentParser(
        description="CUDA ROI prediction with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="n1024-iter1", help="registered input")
    parser.add_argument("--variant", choices=("k1", "k2", "k3"), default="k1", help="CUDA kernel")
    for name, default, help_text in PARAMETERS:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    h = parser.parse_args()
    for name, _, _ in PARAMETERS:
        value = getattr(h, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " must be finite and nonnegative")
        if name in ("cache-hit", "mismatch"):
            if value > 1:
                parser.error("--" + name + " must be in [0, 1]")
        elif not name.endswith("-us") and value == 0:
            parser.error("--" + name + " must be positive")
    seconds = predict(INPUTS[h.input], h.variant, h)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameter values exceed numerical range")
    print(json.dumps(dict(input=h.input, variant=h.variant, predicted_seconds=seconds),
                     allow_nan=False))


if __name__ == "__main__":
    main()
