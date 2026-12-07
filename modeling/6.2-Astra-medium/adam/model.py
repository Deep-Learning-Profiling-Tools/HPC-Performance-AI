#!/usr/bin/env python3
"""Analytical wall time of adam_cuda, in seconds. No benchmark data are loaded.

Evidence paths below are relative to level1/adam. CMakeLists.txt builds
cuda/main.cu and cuda/impl/default.cu for BACKEND=CUDA. inputs.yaml supplies
the three (vector_size N, time_step T, repeat R) tuples and default ID.
cuda/main.cu brackets impl_run(Input, Output) with HPCPERF_ROI_{BEGIN,END}_SYNC.
Host allocation, random initialization, output poisoning and cudaFree(0) context
setup precede the timer. Error checking, impl_release, golden output and the
optional common/reference.h CPU check follow it.

cuda/impl/impl.h specifies FP32 arrays, fixed gradients and accumulating m,v,p.
main selects ADAM_MODE_0 with beta1=.9, beta2=.999, eps=1e-8, grad_scale=256,
step_size=.001 and decay=.5. In default.cu::adam each of ceil(N/256) blocks
has 256 threads. Grid stride >= N so each valid thread processes one element.
All registered N fill their last block. The t loop resets to 1 at each launch.
No convergence test or input-dependent iteration count occurs. Math-library
paths, compiler lowering, instruction dependency stalls and occupancy affect
effective rates. Rates are sustained device-wide source-operation equivalents
for this mix, in decimal billions/s; an FMA counts as two ordinary operations.

The kernel estimate takes the largest resource service time (roofline with
ideal resource overlap). Effective rates allow calibration for shared math
pipelines, uniform warp operands and imperfect latency hiding. No SASS or
hardware timings are assumed. For large N with sustained rates, kernel work
scales with N*T*R, link traffic with N. Compare the two powf per step against
division, sqrt, ordinary math and memory service using their respective rates.
The memory crossover shifts toward bandwidth limitation if intermediate state
is repeatedly transferred. Small grids may underfill the GPU, and fixed API
costs become more important as N falls. Calibrate rates at the relevant grid
size, effective memory level and compiler settings. All defaults are illustrative.
"""

import argparse
import json
import math


DEFAULT_INPUT = "n524288-t200"
INPUTS = {
    DEFAULT_INPUT: (524288, 200, 100),
    "n4194304-t200": (4194304, 200, 100),
    "n12582912-t200": (12582912, 200, 100),
}


def kernel_seconds(n, steps, h):
    """Time for one launch of adam<float,float>, excluding dispatch."""
    # Literal per-step counts: 16 ordinary FP32 ops, 4 divides, 2 powf,
    # 1 sqrtf. Model loop-invariant motion: scaled_grad costs one divide,
    # (1-b1)*scaled_grad and (1-b2)*scaled_grad*scaled_grad cost 2 subtracts
    # and 3 multiplies once per element. Remaining per step: m,v each mul+add,
    # two (1-powf) subtracts, one eps addition, decay* p + ratio (2 ops),
    # p - step_size*update (2 ops). Three divides form the two corrected
    # moments and the update ratio. Uniform bias corrections are charged per
    # lane; calibrate pow/div rates in equivalent lane results per second.
    ordinary = n * (5 + 11 * steps)
    divides = n * (1 + 3 * steps)
    updates = n * steps
    # Coalesced, restrict-qualified arrays: keeping state in registers needs
    # 4 FP32 loads and 3 stores per element per launch. At the opposite
    # endpoint reload/store that state each step (reuse within a step).
    # state_reload is the fraction of additional traffic at the modeled
    # memory interface. Cache residency across launches can raise effective BW.
    memory_bytes = 28 * n * (1 + h.state_reload * (steps - 1))
    return max(ordinary / h.fp32_gops, divides / h.div_gops,
               2 * updates / h.pow_gops, updates / h.sqrt_gops,
               memory_bytes / h.memory_gbs) * 1e-9


def predict(workload, h):
    n, steps, repeat = workload
    # impl_run interleaves four cudaMalloc(4*N) calls with H2D cudaMemcpy.
    # Model serial setup; directional payload rates include pageable malloc
    # buffer staging and link effects. Copy latency is fixed API overhead.
    setup = 4 * (h.alloc_us + h.copy_us) * 1e-6 + 16 * n / (1e9 * h.h2d_gbs)
    # One default stream: m,v,p carry over and kernels cannot overlap.
    # Host argument packing, loop and launch API cost H can overlap the
    # previous GPU service G. First completion at H+G, then every max(H,G).
    host = h.launch_us * 1e-6
    gpu = h.dispatch_us * 1e-6 + kernel_seconds(n, steps, h)
    launches = host + gpu + (repeat - 1) * max(host, gpu)
    # Blocking D2H waits for the final launch, already counted above.
    # sync_us is residual timed boundary/host overhead once work is drained.
    finish = 4 * n / (1e9 * h.d2h_gbs) + (h.copy_us + h.sync_us) * 1e-6
    return setup + launches + finish


def main():
    parser = argparse.ArgumentParser(
        description="Predict the adam_cuda ROI. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT,
                        help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation")
    rates = [
        ("fp32-gops", 20000, "ordinary FP32 GFLOP/s"),
        ("div-gops", 1000, "FP32 division Gresults/s"),
        ("pow-gops", 150, "powf Gresults/s"),
        ("sqrt-gops", 1000, "sqrtf Gresults/s"),
        ("memory-gbs", 1000, "effective kernel memory GB/s"),
        ("h2d-gbs", 24, "pageable host-to-device GB/s"),
        ("d2h-gbs", 24, "pageable device-to-host GB/s"),
    ]
    costs = [
        ("alloc-us", 10, "microseconds per device allocation of 4*N bytes"),
        ("copy-us", 3, "fixed microseconds per cudaMemcpy"),
        ("launch-us", 5, "host microseconds per launch submission"),
        ("dispatch-us", 2, "device dispatch microseconds per launch"),
        ("sync-us", 1, "residual timed host/boundary microseconds per ROI"),
        ("state-reload", 0, "fraction of per-step extra state traffic (0 to 1)"),
    ]
    for name, default, meaning in rates + costs:
        parser.add_argument("--" + name, type=float, default=default, help=meaning)
    args = parser.parse_args()
    for name, _, _ in rates + costs:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " requires a finite nonnegative value")
    for name, _, _ in rates:
        if getattr(args, name.replace("-", "_")) == 0:
            parser.error("--" + name + " requires a positive rate")
    if args.state_reload > 1:
        parser.error("--state-reload exceeds 1")
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("prediction exceeds numeric range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds),
                     allow_nan=False))


if __name__ == "__main__":
    main()
