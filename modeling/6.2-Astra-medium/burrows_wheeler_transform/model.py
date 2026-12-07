#!/usr/bin/env python3
"""Analytical elapsed seconds for the burrows_wheeler_transform CUDA ROI.

Evidence paths are relative to the benchmark directory. inputs.yaml supplies n
(characters) and the default tier. CMakeLists.txt builds one CUDA executable
with cuda/impl/default.cu. cuda/impl/impl.h defines its host-buffer interface.
common/main.cpp times one impl_run between synchronized ROI markers. Seeded
ATCG generation, ETX (common/bwt.hpp), string conversion, output poisoning and
context creation (cuda/device.cu) precede it. The device check, impl_release
(output-buffer free), golden capture and optional CPU transform follow it.

All numerical machine defaults are illustrative assumptions, not measurements.
Supply sustained rates for the target and payload sizes. The sort revisits
4*T+n bytes on each pass. Crossing cache capacity can change the appropriate
bandwidth and gather cost; calibrate these for the working set. Device rates
are per active lane, aggregated over the GPU, with divergence and occupancy
folded into achieved rates. Operation units below are source-level estimates,
not instruction counts. Integer remainder has a separate throughput ceiling.

As T grows the triangular pass count grows too: table traffic scales as
T*log2(T)^2, link traffic as n. At small sizes launch submission and fixed
API costs can dominate. At larger sizes the largest kernel ceiling determines
whether integer issue, modulo throughput, or memory service limits a pass.
Longer common prefixes increase both modulo work and irregular reads.
"""

import argparse
import json
import math

INPUTS = {"n1100000": 1100000, "n8388608": 8388608, "n33554432": 33554432}
DEFAULT_INPUT = "n8388608"
GIGA = 1e9
US = 1e-6
BLOCK = 256


def kernel_time(h, sequential_bytes, gathered_chars, ops, remainders=0):
    """Roofline in seconds. Gather factor is effective serviced bytes per char,
    absorbing transaction amplification and cache reuse. Sequential bytes are
    logical table/output traffic; calibrate bandwidth for masked loads/stores.
    Resources can serve the same kernel concurrently.
    """
    traffic = sequential_bytes + h.gather_bytes * gathered_chars
    return max(traffic / (GIGA * h.device_gbs),
               ops / (GIGA * h.integer_gops),
               remainders / (GIGA * h.mod_gops))


def sort_step(n, table, h):
    """bitonic_sort_step: all T lanes form ixj; exactly T/2 own disjoint pairs.
    compare_rotations stops immediately on a sentinel. With n real positions,
    real-real pairs per pass lie in [max(0,n-T/2), floor(n/2)]. Approximate
    their placement as uniformly mixed for the padded tier. The actual pattern
    depends on (k,j). Mixed pairs = n-2*real; other pairs have two sentinels.
    Approximate half of mixed pairs as out of order. Two sentinels never swap.

    A real pair inspects L characters per rotation, 1 <= L <= n. For two
    independent uniform ATCG strings E[L] ~= sum_i (1/4)^i = 4/3. Rotations
    overlap and later passes can compare close ranks. Use --prefix-chars for
    the pass-averaged *inspected* length, including the mismatching character.
    Assume the mismatch test and return reuse the same loaded characters.
    """
    pairs = table // 2
    real = pairs * (n / table) * ((n - 1) / (table - 1))
    mixed = n - 2 * real
    swaps = real * h.swap_fraction + 0.5 * mixed
    probes = real * h.prefix_chars
    # Per pair: two 4-B index reads, plus two 4-B writes on exchange.
    # Approximate simple integer ops: 5/lane (index, XOR, guards),
    # 6/pair (direction, operand selection, guards), 5/probe (two address
    # adds, char comparison, loop increment/test), plus two modulos/probe.
    return kernel_time(h, 8 * (pairs + swaps), 2 * probes,
                       5 * table + 6 * pairs + 5 * probes, 2 * probes)


def predict(n, h):
    """Model impl_run in source order with one default stream. Host prepares
    scalar sizes, allocates 4*T, n, n bytes and frees the first two buffers.
    Treat allocations and blocking copies as phase boundaries. Link rates
    include pageable host staging into/from the pre-existing string buffers.
    No copy/compute concurrency is assumed. The final D2H waits for the GPU,
    so boundary synchronization adds no further kernel time.

    Charge launch_us for CPU submission (includes k,j loop/argument setup);
    dispatch_us is serialized device dispatch per kernel. Host submissions in
    the sort can run ahead: completion of pass p is max(host submission time,
    previous GPU completion) + dispatch + service. Allocator/free latencies
    exclude waits already charged to the stream. Scalar setup includes host
    padding bit operations, size/grid calculations and fixed ROI overhead.
    """
    levels = (n - 1).bit_length()
    table = 1 << levels
    passes = levels * (levels + 1) // 2  # k=2^a has a values of j
    launch = US * h.launch_us
    dispatch = US * h.dispatch_us
    # generate_table: ceil(T/256) blocks, T divisible by 256 in every tier.
    # One int store per lane; ~7 simple ops for index/stride, guard, select,
    # increment/test. No host initialization or upload of the table.
    generate = launch + dispatch + kernel_time(h, 4 * table, 0, 7 * table)
    upload = US * h.copy_us + n / (GIGA * h.h2d_gbs)
    step = dispatch + sort_step(n, table, h)
    gpu_done = 0.0
    for p in range(1, passes + 1):
        gpu_done = max(p * launch, gpu_done) + step

    # reconstruct_sequence: ceil(n/256) blocks, n table int reads, n output
    # byte stores, n gathered predecessor chars and one runtime modulo each.
    lanes = ((n + BLOCK - 1) // BLOCK) * BLOCK
    reconstruct = launch + dispatch + kernel_time(
        h, 5 * n, n, 4 * lanes + 4 * n, n)
    download = US * h.copy_us + n / (GIGA * h.d2h_gbs)
    # No rotation-table download: the older inputs.yaml ROI prose is stale.
    overhead = US * (h.setup_us + 3 * h.malloc_us + 2 * h.free_us)
    return overhead + generate + upload + gpu_done + reconstruct + download


def main():
    parser = argparse.ArgumentParser(
        description="CUDA BWT ROI model with illustrative, unmeasured defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT,
                        help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation")
    params = [
        ("device-gbs", 1200, "effective device bandwidth (decimal GB/s)"),
        ("gather-bytes", 8, "effective bytes serviced per gathered byte"),
        ("integer-gops", 6000, "simple integer lane operations per ns, GPU total"),
        ("mod-gops", 150, "runtime integer remainder operations per ns, GPU total"),
        ("h2d-gbs", 24, "host-to-device payload bandwidth (decimal GB/s)"),
        ("d2h-gbs", 24, "device-to-host payload bandwidth (decimal GB/s)"),
        ("launch-us", 4, "host submission time per kernel (us)"),
        ("dispatch-us", 1, "device dispatch overhead per kernel (us)"),
        ("copy-us", 3, "fixed time per synchronous copy (us)"),
        ("malloc-us", 10, "fixed time per device allocation (us)"),
        ("free-us", 5, "fixed time per in-ROI device free (us)"),
        ("setup-us", 0.5, "fixed host setup overhead (us)"),
        ("prefix-chars", 4 / 3, "mean inspected characters per real rotation"),
        ("swap-fraction", 0.5, "fraction of real-real comparisons that exchange"),
    ]
    for name, default, help_text in params:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    h = parser.parse_args()
    n = INPUTS[h.input]
    for name, _, _ in params:
        value = getattr(h, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " requires a finite nonnegative value")
        if name.endswith(("-gbs", "-gops")) and value == 0:
            parser.error("--" + name + " must be positive")
    if not 1 <= h.prefix_chars <= n or h.swap_fraction > 1:
        parser.error("require prefix-chars in [1,n] and swap-fraction in [0,1]")
    seconds = predict(n, h)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed the numerical range of the model")
    print(json.dumps({"input": h.input, "variant": h.variant,
                      "predicted_seconds": seconds}, allow_nan=False))


if __name__ == "__main__":
    main()
