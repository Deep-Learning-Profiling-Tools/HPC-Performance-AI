#!/usr/bin/env python3
"""Predict one backprop_cuda training step. All source paths below are relative
to level1/backprop. CMakeLists.txt builds one CUDA target with impl_run from
cuda/impl/default.cu. inputs.yaml supplies the default and all five sizes.
cuda/facetrain.c and cuda/imagenet.c construct/load an N x 16 x 1 network
before training. The two --probe cases change the initial weight distribution
and are registered for correctness; their predictions describe hypothetical
timings. Saturated activations and zero momentum do not skip any loops.

cuda/backprop_cuda.cu:bpnn_train_cuda brackets exactly impl_run with the
synchronized ROI markers. Context creation and result poisoning precede the
timer. Device error checking in the driver, impl_release, weight reflection,
golden capture and optional reference training follow it.

Calibration: all CLI defaults are illustrative assumptions. Use effective
rates for the actual serial CPU loops, pageable CUDA copies and kernel access
patterns. Allocate fixed API costs separately from sustained throughput.
Kernel bandwidth denotes useful bytes/s with the reuse assumptions below;
cache hits, row misalignment, shared-memory barriers and instruction issue can
change that rate. The model assumes sufficient memory and a successful run.

Small grids expose fixed allocation, copy and launch latency. At large N the
leading bytes per input are 288 for host packing (including pointers), 208
for uploads, 76 for downloads, 136 for the forward kernel and roughly 260
for adjustment. Divide each by its respective achieved bandwidth to compare
slopes; also compare the CPU reduction rate and each kernel's compute bound.
"""

import argparse
import json
import math


INPUTS = {
    "n65536": 65536,
    "n524288": 524288,
    "n1048560": 1048560,
    "probe-dpn1-n32": 32,
    "probe-dpn1-n1024": 1024,
}
HIDDEN = 16  # units; also WIDTH and HEIGHT in cuda/backprop.h
FLOAT = 4  # bytes in memory, irrespective of arithmetic precision


def bandwidth_time(byte_count, gb_s):
    return byte_count / 1e9 / gb_s


def copy_time(sizes, gb_s, hw):
    """Blocking cudaMemcpy calls, one API cost per buffer plus payload time."""
    return len(sizes) * hw.copy_us * 1e-6 + bandwidth_time(sum(sizes), gb_s)


def kernel_time(operations, byte_count, gops, blocks, hw):
    """Roofline with a linear utilization ramp up to the chosen grid size.

    Calibrate saturation_blocks for the machine (SM count times blocks/SM
    needed for throughput). Use effective rates inclusive of address math,
    control, shared accesses and barriers. Count a multiply-add as two ops.
    """
    utilization = min(1.0, blocks / hw.saturation_blocks)
    work = max(operations / 1e9 / gops, bandwidth_time(byte_count, hw.gpu_gbs))
    return hw.launch_us * 1e-6 + work / utilization


def forward_time(n, blocks, hw):
    # cuda/impl/backprop_cuda_kernel.cu:bpnn_layerforward_CUDA.
    # 256 products/block, then (8+4+2+1)*16 FP32 reduction adds.
    # Global loads: one input/row and every active weight. Stores: the full
    # active tile (even intermediate sums) and 16 partials/block. The shared
    # input and tile use 16+256 floats/block; eight block barriers include
    # one per reduction level. output_hidden_cuda is allocated but unused.
    weights = HIDDEN * n
    partials = HIDDEN * blocks
    operations = weights + HIDDEN * (HIDDEN - 1) * blocks
    size = FLOAT * (n + 2 * weights + partials)
    return kernel_time(operations, size, hw.forward_gops, blocks, hw)


def adjust_time(n, blocks, hw):
    # bpnn_adjust_weights_cuda updates N*16 cells plus 16 biases in block 0.
    # Assume reuse of the repeated new_dw expression: 3 multiplies, 2 adds
    # per cell; bias omits 1 multiply. Without reuse these become 9 and 7
    # ops. ETA/MOMENTUM are unsuffixed double constants: calibrate the
    # effective mixed-precision rate, including casts, FMA and compiler CSE.
    # One block barrier. Read and write both w and oldw. Count ly once per
    # row and delta once per block (broadcast/reuse) in the useful traffic.
    weights = HIDDEN * n
    operations = 5 * weights + 4 * HIDDEN
    size = FLOAT * (4 * (weights + HIDDEN) + n + blocks * HIDDEN)
    return kernel_time(operations, size, hw.adjust_gops, blocks, hw)


def host_layer_time(blocks, hw):
    # default.cu loops j outside k: 16 dependent sums, stride 16 floats.
    # Use useful bandwidth for this stride; each 64-byte line can be fetched
    # 1..16 times depending on cache residency across the 16 column scans.
    terms = blocks * HIDDEN
    reduction = max(bandwidth_time(FLOAT * terms, hw.reduce_gbs),
                    terms / 1e9 / hw.reduce_gadds)
    # One bias add per hidden unit. cuda/backprop.c: bpnn_layerforward has a
    # 17-term dot; output_error has 2 subs, 2 muls, abs and accumulation.
    # hidden_error per unit: 1 mul-add, 1 sub, 2 muls, abs and accumulation.
    # bpnn_adjust_weights has 17 momentum updates of 5 ops each. Treat these
    # tiny hot arrays as cache-resident. Charge the whole sigmoid separately
    # (negation, exp, add, divide); cost can depend on exp's input range.
    small_ops = HIDDEN + 2 * (HIDDEN + 1) + 6 + 7 * HIDDEN + 5 * (HIDDEN + 1)
    return reduction + small_ops / 1e9 / hw.cpu_gops + (HIDDEN + 1) * hw.sigmoid_ns * 1e-9


def predict(n, hw):
    """Serial critical path in source order (bytes for all buffer sizes)."""
    blocks = n // HIDDEN  # grid(1, blocks), block(16,16); all N divisible
    inputs = FLOAT * (n + 1)
    hidden = FLOAT * (HIDDEN + 1)
    weights = inputs * (HIDDEN + 1)
    partials = FLOAT * blocks * HIDDEN

    # Three mallocs for two flat matrices and partial_sum. Read and write
    # both matrices and fetch two 64-bit row pointers per input row.
    # Effective packing bandwidth absorbs first touch and write allocation.
    elapsed = 3 * hw.malloc_us * 1e-6
    elapsed += bandwidth_time(4 * weights + 16 * (n + 1), hw.pack_gbs)
    # Four cudaMalloc calls (input, hidden output, weights, partials);
    # allocation reserves space, without an explicit memset.
    elapsed += 4 * hw.cuda_malloc_us * 1e-6
    elapsed += copy_time((inputs, weights), hw.h2d_gbs, hw)
    elapsed += forward_time(n, blocks, hw)
    # cudaDeviceSynchronize + cudaGetLastError success path: only residual
    # host overhead here, since forward_time already includes device work.
    elapsed += hw.sync_check_us * 1e-6
    elapsed += copy_time((partials,), hw.d2h_gbs, hw)
    elapsed += host_layer_time(blocks, hw)
    elapsed += 2 * hw.cuda_malloc_us * 1e-6  # hidden delta and old weights
    elapsed += copy_time((hidden, weights, weights), hw.h2d_gbs, hw)
    # Second weights upload restores the original after forward's tile store.
    # Two host error stores may overlap device execution after launch.
    adjust = adjust_time(n, blocks, hw)
    launch = hw.launch_us * 1e-6
    elapsed += launch + max(adjust - launch, bandwidth_time(2 * FLOAT, hw.pack_gbs))
    # Same stream, synchronous D2H waits for adjustment; no separate wait
    # charge. Final D2H completes before the synchronized ROI end.
    return elapsed + copy_time((inputs, weights), hw.d2h_gbs, hw)


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def main():
    parser = argparse.ArgumentParser(
        description="Predict the CUDA backprop ROI with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="n65536", help="registered input ID")
    parser.add_argument("--variant", choices=("default",), default="default", help="CUDA implementation")
    for flag, default, description in (
        ("pack-gbs", 18, "host row flattening, useful GB/s"),
        ("reduce-gbs", 8, "host strided partial reads, useful GB/s"),
        ("reduce-gadds", 1, "host serial reduction, billion additions/s"),
        ("cpu-gops", 4, "host hot scalar arithmetic, billion ops/s"),
        ("sigmoid-ns", 40, "mean host sigmoid time, ns/call"),
        ("gpu-gbs", 700, "saturated GPU global-memory throughput, useful GB/s"),
        ("forward-gops", 5000, "saturated forward compute, billion FP32 ops/s"),
        ("adjust-gops", 1000, "saturated adjustment compute, billion mixed-precision ops/s"),
        ("saturation-blocks", 160, "grid size for full GPU throughput, blocks"),
        ("h2d-gbs", 20, "effective host-to-device payload rate, GB/s"),
        ("d2h-gbs", 18, "effective device-to-host payload rate, GB/s"),
        ("malloc-us", 1, "host allocation overhead, us/call"),
        ("cuda-malloc-us", 10, "device allocation overhead, us/call"),
        ("copy-us", 4, "fixed copy overhead, us/call"),
        ("launch-us", 5, "fixed kernel launch overhead, us/launch"),
        ("sync-check-us", 2, "forward synchronization and error-query overhead, us/pair"),
    ):
        parser.add_argument("--" + flag, type=positive, default=default, help=description)
    args = parser.parse_args()
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds):
        parser.error("hardware parameters produced a prediction outside floating-point range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds),
                     allow_nan=False))


if __name__ == "__main__":
    main()
