#!/usr/bin/env python3
"""Elapsed-time model of del_dot_vec_2d_cuda, built by CMakeLists.txt.

Source paths are relative to level1/del_dot_vec_2d. inputs.yaml supplies
the target zone counts, repetitions and default selection. cuda/main.cu
encloses exactly impl_run(Input, Output) from cuda/impl/impl.h between
HPCPERF_ROI_BEGIN_SYNC and HPCPERF_ROI_END_SYNC. Host mesh generation,
result poisoning and context creation precede this interval. The driver's
error check, impl_release, output capture and optional validation follow it.

All rates and latencies below are illustrative calibration inputs. Use
effective sustained rates for the target machine and transfer sizes. For
ordinary new[] host arrays (common/rp_common.hpp), copy slopes should
include pageable staging and device-side traffic. Fit copy intercepts and
allocation latencies with a warm context. Kernel rates absorb effects of
address arithmetic, instruction scheduling, occupancy and transaction
efficiency. Fixed costs matter most for small inputs. At large sizes the
upload (about 48 bytes/zone), download (8 bytes/zone), and kernel terms
grow roughly linearly. Slow host links favor a transfer bottleneck; with
fast links, stencil reuse, GPU bandwidth and FP64 rates determine which
kernel resource limits throughput. The largest stage dominates ROI time.
"""

import argparse
import json
import math


INPUTS = {
    "size170000-r1": (170000, 1),
    "size1400000-r1": (1400000, 1),
    "size4200000-r1": (4200000, 1),
}
DEFAULT_INPUT = "size1400000-r1"


def mesh(target_size):
    """cuda/main.cu main and ADomain: r real nodes/side, 2+1 ghost nodes/side dimension."""
    r = int(math.sqrt(target_size) + math.sqrt(2.0))
    return r, (r + 3) ** 2, (r - 1) ** 2


def kernel_bytes(r, zones, reuse):
    """Estimated device-memory payload for one evaluation, in bytes.

    In cuda/impl/default.cu, NDSET2D gives offsets 0, 1, jp, jp+1.
    Per thread assume register reuse of the four corners of each of four
    double fields. setRealZones_2d enumerates adjacent zones in row order.
    With perfect spatial reuse each field supplies r*r distinct doubles;
    without inter-zone reuse each supplies 4*zones. Interpolate between
    these streaming estimates. Assume a cold field and one index load and
    one output store per active lane (8-byte ptrdiff_t and double, as in
    the registry footprint). Ignore cache residency from the upload,
    sector overfetch and store amplification in the byte count.
    """
    corners = reuse * r**2 + (1 - reuse) * 4 * zones
    return 4 * 8 * corners + 16 * zones


def kernel_seconds(r, zones, hw):
    """DEL_DOT_VEC_2D_BODY work per active zone is independent of field values.

    Eight gradients each cost three adds/subtracts and one multiply. rarea
    adds four ordinary operations and one divide. dfxdx and dfydy each
    add four operations; affine adds six sums and one divide. The final
    sum adds two operations: 52 ordinary FP64 FLOPs plus two divides.
    Count a fused multiply-add as two FLOPs. Model the divide cost
    additively on the arithmetic path; allow compute and memory service
    to overlap with a roofline max. Effective rates can be calibrated to
    the compiled arithmetic mix. The grid has ceil(zones/256) blocks;
    the ii < iend guard excludes inactive tail lanes from useful work.
    """
    compute = zones * (52e-9 / hw.fp64_gflops + 2e-9 / hw.div_gops)
    memory = kernel_bytes(r, zones, hw.reuse) * 1e-9 / hw.device_gbs
    return max(compute, memory)


def stage_seconds(target_size, reps, hw):
    """impl_run orders allocs, H2D, default-stream launches, sync, then D2H.

    The blocking download returns out.div including ghost cells. The sync
    term is its host/API overhead at the end of the kernel loop; the wait
    for outstanding work is already in kernel_seconds. Launch latency is
    the exposed overhead per launch. Registered inputs all launch once.
    """
    r, nodes, zones = mesh(target_size)
    upload_bytes = 8 * (5 * nodes + zones)
    return {
        "allocation": 6 * hw.malloc_us * 1e-6,
        "upload": 6 * hw.copy_us * 1e-6 + upload_bytes * 1e-9 / hw.h2d_gbs,
        "host_setup_and_check": hw.host_us * 1e-6,
        "launch": reps * hw.launch_us * 1e-6,
        "kernel": reps * kernel_seconds(r, zones, hw),
        "synchronization": hw.sync_us * 1e-6,
        "download": hw.copy_us * 1e-6 + 8 * nodes * 1e-9 / hw.d2h_gbs,
    }


def main():
    parser = argparse.ArgumentParser(
        description="CUDA ROI model with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT)
    parser.add_argument("--variant", choices=["default"], default="default")
    rates = [
        ("h2d-gbs", 24, "pageable host-to-device GB/s"),
        ("d2h-gbs", 24, "pageable device-to-host GB/s"),
        ("device-gbs", 1000, "effective kernel device-memory GB/s"),
        ("fp64-gflops", 5000, "ordinary FP64 GFLOP/s"),
        ("div-gops", 100, "billion FP64 divisions/s"),
    ]
    costs = [
        ("malloc-us", 10, "microseconds per cudaMalloc"),
        ("copy-us", 3, "fixed microseconds per cudaMemcpy"),
        ("launch-us", 5, "exposed microseconds per launch"),
        ("sync-us", 3, "fixed microseconds per in-region cudaDeviceSynchronize"),
        ("host-us", 1, "residual microseconds/call for pointer setup, control and error checking"),
    ]
    for name, default, help_text in rates + costs:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    parser.add_argument("--reuse", type=float, default=0.8,
                        help="fraction of potential inter-zone field traffic savings realized [0,1]")
    args = parser.parse_args()
    for name, _, _ in rates + costs:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (value == 0 and not name.endswith("-us")):
            parser.error("invalid hardware value for --" + name)
    if not 0 <= args.reuse <= 1:
        parser.error("--reuse must be between 0 and 1")
    seconds = sum(stage_seconds(*INPUTS[args.input], args).values())
    if not math.isfinite(seconds):
        parser.error("hardware parameters exceed the numerical range of the model")
    print(json.dumps({"input": args.input, "variant": args.variant, "predicted_seconds": seconds}))


if __name__ == "__main__":
    main()
