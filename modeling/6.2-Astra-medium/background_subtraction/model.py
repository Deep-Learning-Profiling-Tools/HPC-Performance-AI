#!/usr/bin/env python3
"""Analytical wall time for the background_subtraction CUDA ROI.

Evidence paths below are relative to level1/background_subtraction.
inputs.yaml supplies the tiers, dimensions, frame count R, default and seed.
CMakeLists.txt links cuda/main.cu with cuda/impl/{split,merged}.cu in
background_subtraction_{split,merged}_cuda. cuda/impl/impl.h defines the
byte-image interface. The driver's synchronized ROI encloses impl_run only.
Host malloc, mt19937(123) initialization (Tn=128, Bn and frames uniform
bytes), output poisoning and context setup precede it. Error checking,
impl_release, golden capture and the optional common/reference.h CPU pass
follow it.

Both impl_run functions allocate six N-byte arrays (N = width * height):
three frames, Bn, Tn and Mp, including the unused Mp in merged. Allocation
is priced per call, with no explicit initialization pass. Two state uploads
and R frame uploads use pageable host memory. The CPU computes a frame
address, rotates three pointers and tests i >= 2 on each iteration. Each
kernel launches ceil(N/256) blocks of 256 with a bounds guard; all registered
tiers have full blocks. Frames 0 and 1 fill history. Subsequent frames read
the evolving Bn/Tn and use the oldest frame as Img. The last two blocking
downloads return Tn and Bn. Default-stream device operations are ordered;
there is no separate transfer stream or explicit per-frame synchronization.
Waiting for queued work is covered by the sum of service times. Host costs
represent exposed overhead (some dispatch can coincide with execution).

Use effective pageable-copy bandwidths including host staging, effective
kernel bandwidth in logical GB/s and mixed arithmetic throughput in Gop/s.
The latter counts useful scalar source operations, including integer tests,
double arithmetic (unsuffixed constants) and float max. It absorbs address
arithmetic, guards, conversions, contraction, predication and warp divergence.
Bytes count useful operand loads/stores with register reuse inside a kernel.
Cache reuse across kernels, memory transaction amplification on sparse
updates and speculative loads can change the effective bandwidth. Calibrate
rates for the machine, working set and branch mix; defaults are illustrative.

At small N, allocation, copy and launch latencies compete with byte movement.
For larger N the upload slope approaches (R+2)/H2D_bandwidth seconds per
pixel. Compare it with the sum of the kernel slopes below and the download
slope 2/D2H_bandwidth (bandwidths in bytes/s). Within each kernel the larger
of bytes/bandwidth and ops/throughput determines the predicted bottleneck.
Split incurs two extra launches per update and materializes the moving map.
The 6N-byte footprint can affect cache behavior as the tier grows.
"""

import argparse
import json
import math


# Width [pixels], height [pixels], R [frames]; all use one GPU and seed 123.
INPUTS = {
    "w1664-h832-r102": (1664, 832, 102),
    "w4096-h2048-r102": (4096, 2048, 102),
    "w8192-h4096-r102": (8192, 4096, 102),
}
DEFAULT_INPUT = "w4096-h2048-r102"


def kernel_seconds(n, bytes_per_pixel, ops_per_pixel, hw):
    """One launch plus a roofline estimate of its service time [s]."""
    memory = n * bytes_per_pixel / (1e9 * hw.device_gbps)
    arithmetic = n * ops_per_pixel / (1e9 * hw.compute_gops)
    return hw.launch_us * 1e-6 + max(memory, arithmetic)


def update_seconds(n, variant, hw):
    """One processed frame. q and p are average lane fractions, 0 <= p <= q <= 1.

    q passes the first absolute-difference test and evaluates the second
    under short circuit. p passes both and updates. Shared Img and evolving
    Tn correlate the tests. These fractions can be supplied from branch
    statistics; the defaults are scenario inputs. Using both zero or both
    one gives the model's lower and upper work bounds at fixed rates.
    """
    q, p = hw.first_pass, hw.static_fraction
    # Read Img, Img1, Tn, then Img2 on q. Each test is sub, abs, compare.
    detect_bytes = 3 + q
    detect_ops = 3 * (1 + q)
    # Bn update: two multiplies + add, then truncate to byte. Tn uses the
    # updated byte Bn: subtract, two multiplies, add, fmaxf, then truncate.
    if variant == "merged":
        # Reuse Img/Tn and the new byte Bn; read old Bn, write Bn and Tn.
        return kernel_seconds(n, detect_bytes + 3*p, detect_ops + 8*p, hw)

    # findMovingPixels writes Mp for every lane. Both following kernels
    # load and test Mp. Background reads Img/Bn and writes Bn; threshold
    # reads Img/new Bn/Tn and writes Tn on the same p fraction.
    detect = kernel_seconds(n, detect_bytes + 1, detect_ops, hw)
    background = kernel_seconds(n, 1 + 3*p, 1 + 3*p, hw)
    threshold = kernel_seconds(n, 1 + 4*p, 1 + 5*p, hw)
    return detect + background + threshold


def copy_seconds(n, calls, gbps, copy_us):
    """Each cudaMemcpy transfers one N-byte array."""
    return calls * (copy_us * 1e-6 + n / (1e9 * gbps))


def predict(workload, variant, hw):
    width, height, frames = workload
    n = width * height
    allocations = 6 * hw.alloc_us * 1e-6
    uploads = copy_seconds(n, frames + 2, hw.h2d_gbps, hw.copy_us)
    downloads = copy_seconds(n, 2, hw.d2h_gbps, hw.copy_us)
    host_loop = frames * hw.host_frame_us * 1e-6
    kernels = max(0, frames - 2) * update_seconds(n, variant, hw)
    return allocations + uploads + host_loop + kernels + downloads


def main():
    parser = argparse.ArgumentParser(
        description="CUDA ROI model with illustrative, unmeasured defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT,
                        help="registered input ID")
    parser.add_argument("--variant", choices=("split", "merged"), default="split",
                        help="linked CUDA implementation")
    rates = {
        "h2d-gbps": (24, "effective pageable upload GB/s (decimal)"),
        "d2h-gbps": (24, "effective pageable download GB/s (decimal)"),
        "device-gbps": (700, "effective kernel logical GB/s (decimal)"),
        "compute-gops": (2000, "effective mixed scalar Gop/s (decimal)"),
    }
    latencies = {
        "alloc-us": (15, "device allocation microseconds/call"),
        "copy-us": (3, "fixed copy overhead microseconds/call"),
        "launch-us": (4, "exposed launch overhead microseconds/kernel"),
        "host-frame-us": (0.05, "host loop overhead microseconds/frame"),
    }
    for group in (rates, latencies):
        for name, (default, help_text) in group.items():
            parser.add_argument("--" + name, type=float, default=default, help=help_text)
    parser.add_argument("--first-pass", type=float, default=0.5,
                        help="fraction passing first pixel test")
    parser.add_argument("--static-fraction", type=float, default=0.25,
                        help="fraction passing both pixel tests")
    args = parser.parse_args()
    for group in (rates, latencies):
        for name in group:
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value < 0 or (group is rates and value == 0):
                parser.error("invalid value for --" + name)
    if not 0 <= args.static_fraction <= args.first_pass <= 1:
        parser.error("require 0 <= static-fraction <= first-pass <= 1")
    seconds = predict(INPUTS[args.input], args.variant, args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed numerical range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
