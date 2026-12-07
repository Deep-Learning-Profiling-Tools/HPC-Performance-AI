#!/usr/bin/env python3
"""Predict wall seconds for matvec_3d_stencil_cuda on one GPU.

Sources relative to the benchmark directory: inputs.yaml supplies (target zone
count, repetitions); CMakeLists.txt builds cuda/main.cu and cuda/impl/default.cu.
cuda/impl/impl.h defines the host-to-host task. In main, the ROI markers bracket
impl_run. Host generation, b_out poisoning and context creation precede it;
the subsequent error checks, impl_release, golden capture and verification follow.

The model assumes a warm CUDA context, successful calls and sufficient memory.
All machine defaults are illustrative, unmeasured values. For calibration, use
sustained FP64 throughput and effective streaming device bandwidth at the grid
size of interest. Use end-to-end pageable copy rates (host arrays use new[] in
common/rp_common.hpp), with per-call intercepts accounted for separately.
Fit malloc latency for comparable allocation sizes and allocator state. Launch,
setup and sync costs represent exposed overhead, excluding kernel execution.

Fixed call costs matter most for small grids. The large-grid kernel is bandwidth
limited when its FLOP/byte ratio is below sustained FLOP/s divided by byte/s.
Transfers grow with the full padded arrays and can dominate even a bandwidth-
limited kernel when host-device links are slow. Cache retention, transaction
efficiency and small-grid utilization require machine-specific calibration.
"""

import argparse
import json
import math


INPUTS = {
    "size45000-r1": (45000, 1),
    "size440000-r1": (440000, 1),
    "size1400000-r1": (1400000, 1),
}
DEFAULT_INPUT = "size1400000-r1"
WORD = 8  # bytes: double and ptrdiff_t on the assumed 64-bit CUDA platform


def geometry(target_size):
    """cuda/main.cu: setSize truncates the shifted cube root to an integer."""
    nodes = int(target_size ** (1 / 3) + 3 ** (1 / 3))
    side = nodes - 1  # zones in each dimension; indices 2 through nodes
    jp = nodes + 3  # ghost nodes: 2 left, 1 right
    kp = jp * jp
    # ADomain::lpz uses imax=jmax=kmax=nodes+1 and NPZR=1.
    length = (nodes + 1) * (kp + jp + 1) + 1
    return side, length


def kernel_work(side, reuse):
    """Return math FLOPs and estimated device bytes for one matvec_3d launch."""
    zones = side ** 3
    flops = (27 + 26) * zones  # FP64 products and sums; FMA counts as two
    # matvec_3d<<<ceil(zones/256),256>>> gates the tail with ii < iend.
    # setRealZones_3d orders i fastest. Values never change the executed work.
    # Per active lane: 27 x loads, 27 coefficient loads, one index, one b store.
    requested_words = 56 * zones
    # Cold unique-word estimate: x touches a halo of one on every face.
    # ccc touches one cube. Each of the 13 other bases is read on two
    # side^3 cubes offset by one along d axes (set_matrix_aliases). Their
    # intersection is (side-1)^d * side^(3-d). The 13 offsets comprise
    # half the 6 face, 12 edge and 8 corner neighbors.
    coeff_words = zones
    for axes, count in ((1, 3), (2, 6), (3, 4)):
        overlap = (side - 1) ** axes * side ** (3 - axes)
        coeff_words += count * (2 * zones - overlap)
    unique_words = (side + 2) ** 3 + coeff_words + 2 * zones
    # Interpolate from no reuse to perfect intra-launch reuse. These are
    # payload scenarios; cache-line overfetch/writeback, cache service time
    # and index/address overhead are folded into effective bandwidth.
    words = requested_words - reuse * (requested_words - unique_words)
    return flops, WORD * words


def predict(target_size, reps, hw):
    side, length = geometry(target_size)
    zones = side ** 3
    flops, device_bytes = kernel_work(side, hw.reuse)
    kernel_s = max(flops / (1e12 * hw.fp64_tflops),
                   device_bytes / (1e9 * hw.device_gbps))
    # impl_run: b, x, 14 stored coefficient arrays, then the real-zone list.
    # The 13 shifted matrix pointers and all x neighbors alias existing data.
    uploads = 2 + 14 + 1
    h2d_bytes = WORD * (16 * length + zones)
    d2h_bytes = WORD * length
    copy_s = h2d_bytes / (1e9 * hw.h2d_gbps) + d2h_bytes / (1e9 * hw.d2h_gbps)
    api_us = uploads * hw.malloc_us + (uploads + 1) * hw.copy_us
    # set_matrix_aliases sets 13 pointers; set_x_aliases sets 27. setup_us
    # covers both once. launch_us includes grid sizing and argument marshaling.
    # Default-stream launches execute in order. cudaGetLastError and one
    # cudaDeviceSynchronize precede the blocking D2H. The wait for device
    # work is already in kernel_s. No explicit copy/compute overlap.
    host_us = api_us + hw.setup_us + reps * hw.launch_us + hw.sync_us
    return host_us * 1e-6 + copy_s + reps * kernel_s


def main():
    parser = argparse.ArgumentParser(
        description="CUDA ROI prediction with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT,
                        help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation in cuda/impl/default.cu")
    rates = [
        ("fp64-tflops", 10., "sustained FP64 TFLOP/s"),
        ("device-gbps", 1000., "effective device bandwidth in decimal GB/s"),
        ("h2d-gbps", 20., "pageable host-to-device GB/s"),
        ("d2h-gbps", 20., "pageable device-to-host GB/s"),
    ]
    costs = [
        ("malloc-us", 10., "microseconds per device allocation"),
        ("copy-us", 3., "fixed microseconds per copy"),
        ("setup-us", 0.2, "host alias setup microseconds per ROI"),
        ("launch-us", 5., "exposed dispatch microseconds per launch"),
        ("sync-us", 3., "error check and synchronization overhead in microseconds per ROI"),
    ]
    for flag, default, description in rates + costs:
        parser.add_argument("--" + flag, type=float, default=default, help=description)
    parser.add_argument("--reuse", type=float, default=0.5,
                        help="fraction of duplicate load bytes served from cache (0 to 1)")
    args = parser.parse_args()
    for flag, _, _ in rates + costs:
        value = getattr(args, flag.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (flag.endswith(("gbps", "tflops")) and value == 0):
            parser.error("invalid hardware value for --" + flag)
    if not 0 <= args.reuse <= 1:
        parser.error("--reuse must be between 0 and 1")
    seconds = predict(*INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware values exceed the numerical range of the model")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
