#!/usr/bin/env python3
"""Analytical wall time for pressure_cuda (CMakeLists.txt, BACKEND=CUDA).

Paths below are relative to the pressure benchmark. inputs.yaml gives (N
elements per array, R kernel pairs) and the registry default. The final two
entries are correctness probes; their predictions describe the same ROI if
timed. cuda/impl/impl.h defines the host Input and Output. common/rp_common.hpp
defines Real_type = double and allocData uses ordinary pageable new[] storage.
cuda/main.cu brackets impl_run with HPCPERF_ROI_{BEGIN,END}_SYNC. Host setUp,
output poisoning and context creation precede it. The later device error
check, impl_release, reference calculation and golden capture follow it.

cuda/impl/default.cu uses 256 threads/block, ceil(N/256) blocks/launch and
an i < iend guard. Only N lanes access arrays. Four scalar doubles travel as
kernel arguments, with marshalling charged to launch submission. Kernels use
48N logical bytes/pair assuming coalesced access, register intermediates and
one final store per result. Effective bandwidth can account for cache reuse
(especially the 40N-byte working set across probe repetitions), transaction
granularity and partial occupancy. The default models streaming throughput.

pressurecalc2 has three independent-in-sequence tests. Conditional assignments
range from 0 to 3 per lane. For ordinary inputs all three fire; for the two
probes README.md reports taken fractions (0,.8037,.8037) and
(.0168,.8037,.8204). We assume predicated selects, so all lanes pay the same
modeled instruction cost. Actual compiler folding, branches/divergence and
fabs modifiers can be reflected in the effective predicate throughput.

Small N exposes fixed API and dispatch costs. At large N compare each
kernel's bytes/bandwidth with operations/throughput. At R=1, 40N bytes up
and 16N down can dominate both kernels on a slow host link. For large R
the one-time transfers amortize and either GPU service or CPU launch issue
can set throughput. Defaults are illustrative assumptions, never timings.
"""

import argparse
import json
import math


INPUTS = {
    "size210000-r1": (210000, 1),
    "size1700000-r1": (1700000, 1),
    "size5000000-r1": (5000000, 1),
    "probe-randvalue": (1000000, 700),
    "probe-cutoffs": (1000000, 700),
}
DEFAULT_INPUT = "size1700000-r1"
US = 1e-6
GIGA = 1e9


def copy_seconds(n, count, bandwidth, overhead_us):
    """Serial cudaMemcpys. Effective pageable GB/s includes host staging."""
    return count * (overhead_us * US + 8 * n / (bandwidth * GIGA))


def kernel_seconds(n, hw):
    """Roofline per launch. Separate issue resources assumed for FP and tests."""
    memory = hw.device_gbs * GIGA
    arithmetic = hw.fp64_gflops * GIGA
    predicates = hw.predicate_gops * GIGA
    # K1 reads compression, writes bvc, does one add and one multiply.
    first = max(16 * n / memory, 2 * n / arithmetic)
    # K2 reads bvc, e_old, vnewc, writes p_new. One multiply, one fabs,
    # three comparisons and three selects. Count fabs with predicate work.
    second = max(32 * n / memory, n / arithmetic, 7 * n / predicates)
    return (hw.dispatch_us * US + first, hw.dispatch_us * US + second)


def loop_seconds(n, reps, hw):
    """One host issuer, one ordered default stream, one final wait."""
    first, second = kernel_seconds(n, hw)
    host = gpu = 0.0
    for _ in range(reps):
        for service in (first, second):
            host += hw.launch_us * US
            gpu = max(host, gpu) + service
    # cudaGetLastError can overlap the queue tail. Charge the residual
    # non-wait overhead of cudaDeviceSynchronize once, after both finish.
    return max(host + hw.error_check_us * US, gpu) + hw.sync_us * US


def predict(n, reps, hw):
    """Five cudaMallocs of 8N bytes each, H2D, kernel loop, then D2H."""
    return (5 * hw.malloc_us * US
            + copy_seconds(n, 5, hw.h2d_gbs, hw.copy_us)
            + loop_seconds(n, reps, hw)
            + copy_seconds(n, 2, hw.d2h_gbs, hw.copy_us))


def main():
    parser = argparse.ArgumentParser(
        description="Estimate pressure CUDA ROI seconds with illustrative hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT,
                        help="registered input ID")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="cuda/impl/default.cu (Base_CUDA)")
    # Rate slopes and fixed intercepts can be calibrated independently on
    # the target system. Use warm-context, matching size/pageability costs.
    parameters = [
        ("device-gbs", 1000, "effective logical device bandwidth (decimal GB/s)"),
        ("fp64-gflops", 5000, "effective double arithmetic throughput (GFLOP/s)"),
        ("predicate-gops", 5000, "effective fabs/compare/select throughput (Gop/s)"),
        ("h2d-gbs", 20, "effective pageable upload bandwidth (decimal GB/s)"),
        ("d2h-gbs", 20, "effective pageable download bandwidth (decimal GB/s)"),
        ("malloc-us", 10, "warm device allocation cost (us/call)"),
        ("copy-us", 3, "fixed copy setup cost (us/call)"),
        ("launch-us", 3, "host submission including arguments and loop work (us/launch)"),
        ("dispatch-us", 1, "device dispatch cost (us/launch)"),
        ("error-check-us", 0.2, "cudaGetLastError cost (us/call)"),
        ("sync-us", 2, "fixed synchronization cost beyond kernel wait (us)"),
    ]
    for name, default, description in parameters:
        parser.add_argument("--" + name, type=float, default=default, help=description)
    args = parser.parse_args()
    for name, _, _ in parameters:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (value == 0 and not name.endswith("-us")):
            parser.error("invalid hardware value for --" + name)
    seconds = predict(*INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware values yield an unrepresentable time")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
