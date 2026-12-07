#!/usr/bin/env python3
"""CPU-side analytical elapsed-time estimate for hotspot_cuda.

Evidence (paths relative to level1/hotspot): CMakeLists.txt links cuda/main.cu
and cuda/impl/default.cu. cuda/impl/impl.h defines the host grid interface.
inputs.yaml supplies the cases below. N is the expanded square grid side in
cells, H is the pyramid height in steps/launch, T is the simulation length in
steps. Each input is based on a 512-square grid (expansion factor N/512).
Power noise changes values only: all lane predicates depend on geometry.
The 21-step case is a registered correctness probe; its ROI time is hypothetical.

cuda/main.cu: run times one impl_run between HPCPERF_ROI_BEGIN_SYNC and
HPCPERF_ROI_END_SYNC. Host allocation, input parsing/expansion, output poison
and cudaFree(0) context creation precede it. Device error check, impl_release
(three frees), golden capture and file output follow it.

All rates and latencies are illustrative calibration inputs, in decimal SI.
Use effective rates for the selected device, compiler and transfer sizes.
The three allocations can have size-dependent latency; use their mean at N.
For pageable host buffers use end-to-end copy rates including host staging.
Use logical global/shared bandwidths: register reuse, cache hits, sector
overfetch, shared bank conflicts and occupancy affect their attained values.
The kernel roofline assumes throughput overlap across resident blocks. Its
largest term identifies the limiting resource. The stencil rate counts source
arithmetic (FMA = two operations); calibrate for the emitted precision mix
(2.0 is a double literal), contraction and common-subexpression elimination.
Indexing, predicates and warp underutilization are folded into effective
rates. Barrier throughput is in whole-block barrier completions per second.

At fixed H and T, copies and useful work grow as N squared. Startup costs
weigh more on small grids. Larger grids can lose cache reuse. At the three
performance tiers one launch must amortize two uploads and one download;
compare those times with the kernel roofline on the target machine. More
time steps reuse the uploaded fields and increase the kernel share.
"""

import argparse
import json
import math


DEFAULT_INPUT = "g1024-p2-t2-ex2"
INPUTS = {
    DEFAULT_INPUT: (1024, 2, 2),
    "g2048-p2-t2-ex4": (2048, 2, 2),
    "g4096-p2-t2-ex8": (4096, 2, 2),
    "g512-p2-t21-pnoise9": (512, 2, 21),
}
BLOCK = 16  # default.cu BLOCK_SIZE fallback; no per-target override


def active_cells(n, blocks_per_side, height, steps, inset):
    """Sum clipped intervals on one axis and square for the Cartesian grid.

    In calculate_temp each block starts at b*(BLOCK-2*steps)-height.
    For the remainder launch both the border and dimGrid still use the
    original height. Count repeated halo cells once per participating block.
    inset=0 counts valid loads; inset=j counts updates at substep j (1-based).
    """
    axis_count = 0
    for b in range(blocks_per_side):
        start = b * (BLOCK - 2 * steps) - height
        lo = max(0, start + inset)
        hi = min(n, start + BLOCK - inset)
        axis_count += max(0, hi - lo)
    return axis_count ** 2


def kernel_seconds(n, height, steps, hw):
    """One calculate_temp launch, excluding dispatch."""
    stride = BLOCK - 2 * height
    side = (n + stride - 1) // stride
    blocks = side ** 2
    counts = [active_cells(n, side, height, steps, j) for j in range(steps + 1)]
    loaded, stored = counts[0], counts[-1]
    updates = sum(counts[1:])
    # Two float loads per valid lane, one final float store per computed lane.
    global_bytes = 4 * (2 * loaded + stored)
    # Two shared tile writes on load. Per update read center, four neighbors
    # and power (center reused in registers), write temp_t. Intermediate
    # results are read and written back to temp_on_cuda; final stores read temp_t.
    shared_bytes = 4 * (2 * loaded + 7 * updates + 2 * (updates - stored) + stored)
    # Each planar second difference and scaling takes four ops per axis;
    # leakage takes two, sum with power three, and scale/add to center two.
    # Four uniform quotient expressions precede the bounds checks; count
    # per launched lane and calibrate effective rate for compiler hoisting.
    math_time = (15 * updates / (hw.stencil_gops * 1e9)
                 + 4 * blocks * BLOCK ** 2 / (hw.quotient_gops * 1e9))
    # One barrier after load, one per update step and one per intermediate copy.
    return max(math_time, global_bytes / (hw.global_gbs * 1e9),
               shared_bytes / (hw.shared_gbs * 1e9),
               2 * steps * blocks / (hw.barrier_mblocks * 1e6))


def predict(workload, hw):
    """Model impl_run and the default-stream queue in compute_tran_temp."""
    n, height, total = workload
    grid_bytes = 4 * n ** 2
    # Two temperature allocations, one power allocation, two H2D copies.
    # Approximate uploads as completed at the start of the launch sequence.
    before = ((hw.host_setup_us + 3 * hw.alloc_us + 2 * hw.copy_us) * 1e-6
              + 2 * grid_bytes / (hw.h2d_gbs * 1e9))
    # Host setup covers geometry, dim3, Cap/Rx/Ry/Rz/step. Per-launch host
    # latency includes loop, ping-pong swap, argument packing and enqueue.
    # CPU may enqueue the next launch during the previous kernel. Device
    # kernels serialize; final synchronous D2H waits for the last producer.
    host_ready = device_ready = 0.0
    for t in range(0, total, height):
        host_ready += hw.launch_us * 1e-6
        steps = min(height, total - t)
        device_ready = max(host_ready, device_ready) + kernel_seconds(n, height, steps, hw)
    after = grid_bytes / (hw.d2h_gbs * 1e9) + (hw.copy_us + hw.sync_us) * 1e-6
    return before + device_ready + after


def main():
    parser = argparse.ArgumentParser(
        description="Predict hotspot CUDA ROI seconds. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    parameters = [
        ("h2d-gbs", 24, "pageable host-to-device payload GB/s"),
        ("d2h-gbs", 24, "pageable device-to-host payload GB/s"),
        ("global-gbs", 800, "effective kernel global-memory GB/s"),
        ("shared-gbs", 8000, "effective kernel shared-memory GB/s"),
        ("stencil-gops", 10000, "effective stencil arithmetic Gop/s"),
        ("quotient-gops", 1000, "effective coefficient quotients Gop/s"),
        ("barrier-mblocks", 500, "million block barrier completions/s"),
        ("alloc-us", 20, "microseconds per cudaMalloc"),
        ("copy-us", 4, "fixed microseconds per cudaMemcpy"),
        ("host-setup-us", 1, "microseconds for fixed host calculations and control"),
        ("launch-us", 5, "host microseconds per kernel submission"),
        ("sync-us", 0, "residual ROI synchronization overhead in microseconds"),
    ]
    for name, default, help_text in parameters:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in parameters:
        value = getattr(args, name.replace("-", "_"))
        latency = name.endswith("-us")
        if not math.isfinite(value) or value < 0 or (value == 0 and not latency):
            parser.error("--" + name + " requires a finite " +
                         ("nonnegative" if latency else "positive") + " value")
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware parameters exceed the numerical range of the model")
    print(json.dumps({"input": args.input, "variant": args.variant, "predicted_seconds": seconds}))


if __name__ == "__main__":
    main()
