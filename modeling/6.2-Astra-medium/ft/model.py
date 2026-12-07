#!/usr/bin/env python3
"""Analytical wall time for the single-GPU ft_cuda ROI. Units are SI.

Evidence relative to level1/ft: inputs.yaml registers class-s/w/a (default A);
inputs/npbparams.{S,W,A}.hpp give (NX,NY,NZ,NITER_DEFAULT) below. CMakeLists.txt
links cuda/main.cu, cuda/impl/default.cu and common NPB routines. The driver
brackets impl_run with HPCPERF_ROI_BEGIN_SYNC / END_SYNC. Device discovery,
context creation, output poisoning, impl_release, verification and reporting
are outside. The unused init_ui kernel contributes zero launches.

Rates below are illustrative calibration inputs. Device GB/s refers to useful
array bytes per second: cache residency, transactions, block shape, addressing
and instruction overhead can change it. Calibrate against the relevant access
patterns. Working storage is 72*N + 8*NZ + 16*MAXDIM + 16*(iterations+1)
bytes (four complex grids, double twiddles and three small arrays). Assume it
fits in device memory. FFT intermediates repeatedly traverse global arrays;
small grids may benefit from cache. At saturation the butterfly intensity is
about 5/32 FLOP/B with cached roots. Compare this with FP64 FLOP/s divided by
bandwidth to determine the limiting roof. Short grids expose fixed launch
and allocation costs and offer fewer independent FFT lines. Increasing NX*NY
also lengthens the serial RNG chain regardless of aggregate GPU throughput.
All loop bounds and checksum addresses are determined by the class.
"""
import argparse
import json
import math


INPUTS = {"class-s": (64, 64, 64, 6), "class-w": (128, 128, 32, 6),
          "class-a": (256, 256, 128, 6)}

# All defaults are illustrative, with no fitted benchmark times.
PARAMETERS = {
    "device-gbps": (600, "effective global array bandwidth (decimal GB/s)"),
    "fp64-gflops": (5000, "effective FP64 GFLOP/s, FMA counts twice"),
    "transpose-efficiency": (0.5, "X pack/unpack bandwidth fraction (0,1]"),
    "saturation-lines": (8192, "independent FFT lines needed for full throughput"),
    "exp-giga-per-s": (10, "billions of indexed double exponentials/s"),
    "rng-step-ns": (18, "effective ns per dependent RNG draw within one plane"),
    "atomic-ns": (4, "effective ns per contended checksum double atomic"),
    "link-gbps": (12, "host/device payload bandwidth (decimal GB/s)"),
    "copy-us": (5, "fixed overhead per synchronous copy (us)"),
    "alloc-us": (15, "mean us per cudaMalloc at the selected allocation sizes"),
    "launch-us": (3, "effective exposed dispatch cost per kernel (us)"),
    "memset-us": (3, "fixed checksum zero-fill overhead (us)"),
    "sync-us": (3, "overhead per device fence after preceding work completes (us)"),
    "host-randlc-ns": (20, "ns per scalar host randlc including loop overhead"),
    "host-root-ns": (30, "ns per host root including angle, sin, cos and store"),
}


def roof(h, byte_count, flops=0):
    """Seconds at the slower of streaming and arithmetic throughput."""
    return max(byte_count / (h.device_gbps * 1e9), flops / (h.fp64_gflops * 1e9))


def copy_time(h, byte_count):
    return h.copy_us * 1e-6 + byte_count / (h.link_gbps * 1e9)


def setup_time(h, x, y, z, iterations):
    """setup_gpu, compute_indexmap_gpu, compute_initial_conditions_gpu, fft_init_gpu."""
    n = x * y * z
    dim = max(x, y, z)
    sums_bytes = 16 * (iterations + 1)
    # Eight allocations; only sums receives cudaMemset. Size-dependent allocation
    # and small host launch-geometry calculations are folded into mean alloc-us.
    alloc = 8 * h.alloc_us * 1e-6 + h.memset_us * 1e-6 + roof(h, sums_bytes)
    launch = h.launch_us * 1e-6
    # One AP*radius_squared, exp, and double store per point. Integer index
    # work is included in the effective indexed exponential throughput.
    index = max(roof(h, 8*n, n), n / (h.exp_giga_per_s * 1e9))
    # ipow46(A,0) returns immediately. For power-of-two E=2*NX*NY the
    # other ipow46 takes log2(E) squarings and one final randlc. One initial
    # randlc and NZ-1 advances supply starts[]. See common/c_randdp.cpp.
    seed_calls = (2*x*y).bit_length() + z
    seeds = seed_calls * h.host_randlc_ns * 1e-9
    # vranlc_device emits two doubles per point, 16 FP ops and three
    # truncations per draw with multiplier split hoisted. One thread per plane
    # executes 2*NX*NY dependent draws. Assume the NZ chains progress together;
    # effective step latency includes conversion, stalls and strided stores.
    rng = max(roof(h, 16*n + 8*z, 16*2*n), 2*x*y * h.rng_step_ns * 1e-9)
    # Sum 1+2+...+dim/2 angles. Root [0] is a header.
    roots = (dim - 1) * h.host_root_ns * 1e-9
    # Host setup functions run in order. After each launch the CPU can
    # prepare the next table. Model pageable cudaMemcpy as a blocking stream
    # boundary; device operations never overlap each other. Explicit setup fence.
    return (alloc + launch + max(index, seeds) + copy_time(h, 8*z)
            + launch + max(rng, roots) + copy_time(h, 16*dim) + h.sync_us*1e-6)


def fft_time(h, dims):
    """fft_gpu calls cffts{1,2,3}_gpu in XYZ or ZYX order, nine launches."""
    x, y, z = dims
    n = x*y*z
    total = 9*h.launch_us*1e-6
    for axis, length in enumerate(dims):
        stages = length.bit_length() - 1
        # Kernels 1 and 3 each read and write one dcomplex per point.
        # X transposes the layout in each direction. Y/Z copy contiguously.
        efficiency = h.transpose_efficiency if axis == 0 else 1
        total += 2 * roof(h, 32*n) / efficiency
        # Kernel 2: one thread per line. N/2 butterflies per stage, each
        # with 2 sums, 2 differences, 4 multiplies and 2 more adds/subs.
        # Assume common subexpressions reused and root sign folded/cached.
        # Roots (16 B each) are reused across lines; charge one cold fill
        # of the length-1 distinct roots. Odd stage counts copy y1 to y0.
        traffic = 32*n*(stages + stages % 2) + 16*(length-1)
        utilization = min(1, (n // length) / h.saturation_lines)
        total += roof(h, traffic, 5*n*stages) / utilization
    return total


def checksum_time(h):
    """checksum_gpu_kernel uses 1024 samples, 32 threads/block on all tiers."""
    samples, blocks = 1024, 32
    # One gathered dcomplex/sample (indices repeat, useful bytes). Each
    # shared tree uses 31 complex adds and 5 reduction steps plus initial
    # barrier; assume shared work/barriers are minor at this fixed size.
    # Two normalizations and two atomic adds per block, same pair of doubles.
    flops = 2*(samples-blocks) + 2*blocks
    return (h.launch_us*1e-6 + roof(h, 16*samples, flops)
            + 2*blocks*h.atomic_ns*1e-9)


def predict(h):
    x, y, z, iterations = INPUTS[h.input]
    n = x*y*z
    fft = fft_time(h, (x, y, z))
    # evolve_gpu_kernel loads one complex and one double, multiplies both
    # components and writes two complex arrays (assume register forwarding).
    evolve = h.launch_us*1e-6 + roof(h, 56*n, 2*n)
    # Default stream: one forward FFT then ordered evolve/inverse/checksum
    # per step. Total launches 2+9+11*iterations. D2H drains all pending
    # work. Charge one residual ROI end fence; begin assumes idle device.
    return (setup_time(h, x, y, z, iterations) + fft
            + iterations*(evolve + fft + checksum_time(h))
            + copy_time(h, 16*(iterations+1)) + h.sync_us*1e-6)


def positive(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def main():
    parser = argparse.ArgumentParser(
        description="FT CUDA ROI prediction in seconds using illustrative hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="class-a", help="registered input")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation from cuda/impl/default.cu")
    for name, (default, units) in PARAMETERS.items():
        parser.add_argument("--" + name, type=positive, default=default, help=units)
    args = parser.parse_args()
    if args.transpose_efficiency > 1:
        parser.error("--transpose-efficiency must be at most 1")
    seconds = predict(args)
    if not math.isfinite(seconds):
        parser.error("time exceeds the numerical range for these parameters")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
