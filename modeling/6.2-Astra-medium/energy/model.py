#!/usr/bin/env python3
"""Elapsed seconds for energy_cuda (CMakeLists.txt, BACKEND=CUDA).

All source paths below are relative to level1/energy. inputs.yaml supplies the
registry, including two correctness-only probes whose ROI costs can be estimated
with the same equations. cuda/main.cu::main brackets impl_run with synchronized
ROI markers. setUp, output poisoning, context creation, the subsequent error
check, impl_release, verification and golden capture lie outside the interval.

Units are decimal GB, GFLOP, Gop, seconds and microseconds. All hardware
defaults are illustrative assumptions. For calibration use effective pageable
copy bandwidths (host arrays are new[] in common/rp_common.hpp), warm-context
allocation and API latencies, sustained GPU bandwidth for the working set,
and FP64 throughput for this instruction mix. Kernel bytes count logical
loads/stores with register reuse within an element. Cache reuse across launches
can raise the effective bandwidth; sparse warp accesses can lower it.

Fixed API costs matter more at small N. At large N compare the 120 B/element
upload and 16 B/element download at link rates with the per-pass kernel times
at device rates. The three performance tiers stream 216 logical B/element per
pass, with little arithmetic. The probes amortize transfers over 130 passes
and activate division and sqrt. A slower FP64 unit can change the limiting
resource. This is a throughput model, without explicit occupancy or cache
simulation; small grids can require size-specific effective rates.
"""

import argparse
import json
import math


# (elements, repetitions, fraction delvc <= 0, conditional sqrt fractions
# in bodies 2, 5, 6). initData gives strictly positive values. initDataRandSign
# tests rand()/RAND_MAX < 0.5. For probe-cutoffs, inputs.yaml gives approximate
# floor incidences of .137, .501, .501 among ALL elements with .501 compressed.
INPUTS = {
    "size70000-r1": (70000, 1, 0, (0, 0, 0)),
    "size560000-r1": (560000, 1, 0, (0, 0, 0)),
    "size1700000-r1": (1700000, 1, 0, (0, 0, 0)),
    "probe-randsign": (1000000, 130, .501, (1, 1, 1)),
    "probe-cutoffs": (1000000, 130, .501, (1 - .137 / .501, 0, 0)),
}
DEFAULT_INPUT = "size1700000-r1"


def kernel_counts(f, sqrt_fractions):
    """Per valid element: (8-byte words, add/sub/mul, divide, sqrt, abs/compare).

    cuda/impl/default.cu::ENERGY_BODY1..6, source arithmetic, FMA = 2 FLOPs.
    Counts are lane averages. Assume predicated clamps with register temporaries
    and a single final store. Branch assignments, indexing, guard i<iend and
    instruction scheduling are absorbed into effective throughput. Extra work
    scales with compressed fraction f in [0,1]; each conditional sqrt fraction
    is also in [0,1]. Mixed warps can issue the expensive path with idle lanes.
    """
    s2, s5, s6 = sqrt_fractions
    return (
        # Five inputs, one output; three multiplies and three adds/subtracts.
        (6, 6, 0, 0, 0),
        # delvc -> q_new, plus seven reads for vhalf, ssc and viscosity.
        (2 + 7*f, 8*f, 2*f, f*s2, 1 + f),
        # Six reads incl. old e_new, one write; four multiplies, four adds.
        (7, 8, 0, 0, 0),
        # e_new and work -> e_new, multiply-add, fabs and two comparisons.
        (3, 2, 0, 0, 3),
        # Seven base reads and one store. Compression adds pbvc,vnewc,bvc,
        # ql_old,qq_old; p_new and e_new are already needed. Count /6 as a
        # division at source level; calibrate for compiler strength reduction.
        (8 + 5*f, 9 + 7*f, 1 + f, f*s5, 4 + f),
        # Only delvc always read; seven more reads and one store if compressed.
        (1 + 8*f, 7*f, f, f*s6, 1 + 3*f),
    )


def kernel_seconds(n, counts, hw):
    words, arithmetic, divisions, roots, predicates = counts
    # Approximate shared execution cost by summing equivalent service times.
    # Overlap arithmetic with streaming memory traffic (per-kernel roofline).
    compute = ((arithmetic + predicates) / hw.fp64_gflops
               + divisions / hw.div_gops + roots / hw.sqrt_gops)
    return n * 1e-9 * max(8 * words / hw.device_gbs, compute)


def predict(workload, hw):
    n, reps, compressed, sqrt_fractions = workload
    # impl.h Input and impl_run::ENERGY_ARRAYS(DALLOC): 15 malloc/copy
    # pairs, even the initial e_new and q_new. Four scalars are passed through
    # launch arguments. Effective copy rates include host staging if present.
    upload = 15 * ((hw.alloc_us + hw.copy_us) * 1e-6 + 8*n*1e-9 / hw.h2d_gbs)
    download = 2 * (hw.copy_us * 1e-6 + 8*n*1e-9 / hw.d2h_gbs)
    stages = [kernel_seconds(n, row, hw)
              for row in kernel_counts(compressed, sqrt_fractions)]
    # Each launch has ceil(n/256) blocks of 256; excess lanes skip the body.
    # CPU submits asynchronously while the single default stream executes in
    # order. launch_us includes loop/index work and argument marshalling.
    host = device = 0.0
    for _ in range(reps):
        for seconds in stages:
            host += hw.launch_us * 1e-6
            device = max(host, device) + hw.dispatch_us * 1e-6 + seconds
    # cudaGetLastError on host, then cudaDeviceSynchronize drains pending work.
    # sync_us is residual call cost excluding the wait already in max().
    drained = max(host + hw.check_us * 1e-6, device) + hw.sync_us * 1e-6
    return upload + drained + download


def main():
    parser = argparse.ArgumentParser(
        description="CUDA energy ROI prediction. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT,
                        help="registered input ID")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="cuda/impl/default.cu (Base_CUDA)")
    for name, value, meaning in (
        ("h2d-gbs", 24, "effective pageable upload GB/s"),
        ("d2h-gbs", 24, "effective pageable download GB/s"),
        ("device-gbs", 1000, "effective device array bandwidth GB/s"),
        ("fp64-gflops", 8000, "FP64 GFLOP/s; abs/compare assigned one op each"),
        ("div-gops", 500, "effective FP64 division Gop/s"),
        ("sqrt-gops", 500, "effective FP64 square root Gop/s"),
        ("alloc-us", 12, "microseconds per device allocation"),
        ("copy-us", 4, "fixed microseconds per CUDA copy"),
        ("launch-us", 4, "host microseconds per kernel submission"),
        ("dispatch-us", 1, "device microseconds of startup per kernel"),
        ("check-us", 0.5, "host microseconds for last-error query"),
        ("sync-us", 3, "fixed microseconds for device synchronization"),
    ):
        parser.add_argument("--" + name, type=float, default=value, help=meaning)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if name in ("input", "variant"):
            continue
        if not math.isfinite(value) or value < 0 or (value == 0 and not name.endswith("_us")):
            parser.error("invalid rate or latency for --" + name.replace("_", "-"))
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds):
        parser.error("hardware parameters exceed numeric range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
