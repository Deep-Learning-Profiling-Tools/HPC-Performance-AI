#!/usr/bin/env python3
"""Elapsed seconds for the nbody_cuda ROI. All defaults are illustrative.

Evidence paths are relative to level1/nbody. CMakeLists.txt links cuda/main.cu,
cuda/GSimulation.cu and cuda/impl/default.cu. inputs.yaml supplies N (particles)
and S (steps) below. cuda/impl/impl.h specifies dt=0.1 simulation time units.
Particle.hpp and type.hpp in cuda/ define ten 4-byte floats per Particle.
The device arrays occupy 44N bytes. Positions and masses affect values only:
the loops have fixed trip counts, including self interactions.

GSimulation::Start brackets impl_run with synchronized ROI markers. Input
generation, state poisoning and context creation precede it. impl_release,
error checks, capture and optional verification follow it.

Timing convention: decimal GB, TFLOP, Gop. Effective sustained rates should
be calibrated for the target GPU, host and CUDA runtime. The per-kernel roof
is the maximum of concurrent resource demands. Default-stream dependencies
serialize the device stages. The blocking scalar D2H waits for the three
kernels, and the host consumes its result before submitting the next step.
The final blocking D2H drains the stream. Launch/copy latencies represent
exposed overhead only, since host submission can overlap queued device work.
Approximate the two allocations and pageable uploads as serial. Fold staging
into directional pageable bandwidth/latency, and residual ROI boundary cost
into fixed host overhead. No extra per-step device synchronization.

Small grids can leave SMs idle. For larger grids the force loop grows as N^2
while update, serial sum, link payloads and host zeroing grow as N at fixed S.
Within the force loop the limiting resource depends on FP32/rsqrt throughput,
warp load service and cache reuse. A low one-thread reduction rate or high
launch/copy latency can dominate before the quadratic term takes over.
"""

import argparse
import json
import math


INPUTS = {"n5632-s10": (5632, 10), "n16000-s10": (16000, 10),
          "n45056-s10": (45056, 10)}
DEFAULT_INPUT = "n16000-s10"


def parallel_fraction(n, sm_count):
    """256 threads/block, ceil(N/256) blocks. Assume one block can occupy
    each active SM. Use attained full-grid rates including occupancy,
    instruction mix and dependency stalls. Ignore partial-wave tails."""
    return min(1.0, ((n + 255) // 256) / sm_count)


def force_seconds(n, h):
    """accelerate_particles: per ordered pair, 3 subtractions, 6 distance
    FLOPs, 4 strength multiplies, 3 multiply-adds (6 FLOPs) and one rsqrtf.
    Model p[i] read/write as 80 B per target (whole struct assignment).
    Assume scalarized p[j] loads of just xyz and mass: logical 16N^2 B.
    Lanes share j, so charge 16 useful B per warp per j at the cache port.
    cache_gbs uses useful bytes after broadcast; calibrate for instruction
    issue and sector granularity. At DRAM the AoS scan spans 40N bytes;
    effective scans range from one cold shared scan to one per target warp.
    miss_fraction interpolates these extremes, absorbing cache capacity,
    inter-warp reuse and scheduling. Estimate it per N from DRAM traffic.
    No explicit shared-memory tiling appears in the source."""
    pairs = n * n
    warps = (n + 31) // 32
    scans = 1 + (warps - 1) * h.miss_fraction
    fraction = parallel_fraction(n, h.sm_count)
    target_bytes = 80 * n
    return max(19 * pairs / (h.fp32_tflops * 1e12),
               pairs / (h.rsqrt_gops * 1e9),
               (target_bytes + 16 * warps * n) / (h.cache_gbs * 1e9),
               (target_bytes + 40 * n * scans) / (h.device_gbs * 1e9)) / fraction


def update_seconds(n, h):
    """update_particles: six multiply-adds for v,x; energy uses three
    squares, two adds and one multiply (6 despite the source's '7flops'
    comment). Zeroing acc costs stores. Read/write one Particle plus e store:
    40+40+4 B per particle. Use effective streaming bandwidth for this AoS."""
    return max(18 * n / (h.fp32_tflops * 1e12),
               84 * n / (h.device_gbs * 1e9)) / parallel_fraction(n, h.sm_count)


def reduction_seconds(n, h):
    """accumulate_energy<<<1,1>>>: N-1 dependent adds. A register sum
    reads 4N B and stores 4 B; a literal read/modify/write requests up to
    12(N-1) B before caching. Use the register-sum payload with effective
    one-thread bandwidth calibrated in useful bytes/s, and an exposed
    dependency/loop time per addition. This kernel cannot use chip-wide
    arithmetic throughput."""
    return max((n - 1) * h.serial_ns * 1e-9,
               (4 * n + 4) / (h.serial_gbs * 1e9))


def copy_seconds(size, gbs, overhead_us):
    return overhead_us * 1e-6 + size / (gbs * 1e9)


def default_seconds(n, steps, h):
    """impl_run: host vector allocation/destruction and scalar setup in
    host_fixed_us; initialization writes 4N bytes. Two cudaMalloc calls.
    Host step overhead includes loop control, reading energy[0] and scaling
    by 0.5; final assignment is included in fixed overhead."""
    setup = ((h.host_fixed_us + 2 * h.malloc_us) * 1e-6
             + 4 * n / (h.host_gbs * 1e9))
    uploads = (copy_seconds(40 * n, h.h2d_gbs, h.copy_us)
               + copy_seconds(4 * n, h.h2d_gbs, h.copy_us))
    step = (force_seconds(n, h) + update_seconds(n, h) + reduction_seconds(n, h)
            + (3 * h.launch_us + h.host_step_us) * 1e-6
            + copy_seconds(4, h.d2h_gbs, h.copy_us))
    return setup + uploads + steps * step + copy_seconds(40 * n, h.d2h_gbs, h.copy_us)


VARIANTS = {"default": default_seconds}


def main():
    parser = argparse.ArgumentParser(
        description="CUDA nbody ROI estimate. All hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registered input")
    parser.add_argument("--variant", choices=VARIANTS, default="default", help="CUDA implementation")
    parser.add_argument("--sm-count", type=int, default=80, help="GPU multiprocessors")
    rates = [
        ("fp32-tflops", 15, "sustained FP32 TFLOP/s, FMA counts twice"),
        ("rsqrt-gops", 1000, "sustained billion reciprocal square roots/s"),
        ("cache-gbs", 4000, "warp-broadcast effective cache GB/s"),
        ("device-gbs", 800, "effective GPU streaming GB/s"),
        ("serial-gbs", 1, "one-thread useful reduction GB/s"),
        ("serial-ns", 5, "dependent sum/loop ns per iteration"),
        ("h2d-gbs", 20, "pageable upload GB/s"),
        ("d2h-gbs", 18, "pageable download GB/s"),
        ("host-gbs", 25, "host vector zero-fill GB/s"),
    ]
    costs = [
        ("malloc-us", 10, "microseconds per device allocation"),
        ("copy-us", 4, "fixed microseconds per copy, including completion overhead"),
        ("launch-us", 3, "exposed microseconds per kernel launch"),
        ("host-step-us", 0.1, "host scalar and loop microseconds per step"),
        ("host-fixed-us", 1, "other fixed ROI host microseconds"),
    ]
    for name, default, description in rates + costs:
        parser.add_argument("--" + name, type=float, default=default, help=description)
    parser.add_argument("--miss-fraction", type=float, default=0.01,
                        help="fraction of repeated warp scans serviced by DRAM (0 to 1)")
    h = parser.parse_args()
    if h.sm_count < 1 or not 0 <= h.miss_fraction <= 1:
        parser.error("require positive SM count and miss fraction in [0, 1]")
    for name, _, _ in rates + costs:
        value = getattr(h, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (value == 0 and name in {r[0] for r in rates}):
            parser.error("invalid hardware parameter --" + name)
    seconds = VARIANTS[h.variant](*INPUTS[h.input], h)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware parameters produce an unrepresentable duration")
    print(json.dumps({"input": h.input, "variant": h.variant, "predicted_seconds": seconds}))


if __name__ == "__main__":
    main()
