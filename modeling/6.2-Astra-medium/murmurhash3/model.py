#!/usr/bin/env python3
"""Analytical wall time of murmurhash3_cuda, in seconds.

Source paths below are relative to level1/murmurhash3. CMakeLists.txt links
cuda/main.cu and cuda/impl/default.cu for BACKEND=CUDA. cuda/impl/impl.h
defines the host input/output contract. main times impl_run between synchronized
ROI markers. Key generation, optional CPU hash, output poisoning and context
setup precede it. The error check, impl_release and golden capture follow it.

All default machine parameters are illustrative, unmeasured calibration inputs.
Use decimal GB and calibrate effective rates for the same access patterns.
For small grids only a fraction of device resources issue work, while fixed
API costs matter most for small buffers. Once the grid fills the device,
compare time per packed byte for packing, pageable upload, and hashing. The
kernel changes from issue-limited to bandwidth-limited when time to move its
logical bytes exceeds time to issue its hash operations. Faster device memory
alone cannot reduce the serial host packing or link time.
"""

import argparse
import json
import math


# inputs.yaml: (number of keys, launches, footprint in bytes).
# The registry defines footprint = sum(length[i]) + 24 bytes/key.
INPUTS = {
    "k1700-r1": (1700, 1, 8533389),
    "k13000-r1": (13000, 1, 65468013),
    "k40000-r1": (40000, 1, 201593935),
}
DEFAULT_INPUT = "k40000-r1"


def packing_seconds(n, payload, hw):
    """impl_run: two mallocs, serial exclusive-offset construction and N memcpys.

    Prefix loop reads N uint32 lengths and writes N+1 offsets. Model its
    dependent additions at a sustained single-thread prefix rate, subject
    to host bandwidth. Packing reads and writes payload bytes, and reads one
    offset, length and pointer (64-bit host) per key. Per-copy overhead models
    pointer chasing and setup. Calibrate host bandwidth for scattered sources
    and first-touch destinations, including cache/write-allocation effects.
    """
    prefix = max(n / (hw.prefix_gkeys_s * 1e9),
                 (8 * n + 4) / (hw.host_gb_s * 1e9))
    pack = (2 * payload + 16 * n) / (hw.host_gb_s * 1e9)
    return 2 * hw.host_alloc_us * 1e-6 + prefix + pack + n * hw.pack_ns_key * 1e-9


def hash_operations(n, payload):
    """Useful 64-bit source operations per pass in MurmurHash3_x64_128.

    For lengths L_i, body count B=sum(floor(L_i/16)), tail bytes
    T=sum(L_i%16), so (payload-15*N)/16 <= B <= payload/16.
    main uses rand()%10000. Approximate residues as uniform (10000 is a
    multiple of 16), E[T]=7.5*N. Key contents do not change the work.
    Count each rotate as one operation. Two getblock64 calls assemble
    16 bytes with 16 shifts and 16 ORs (including identity operations).
    Body mixing adds 6 multiplies, 4 rotates, 2 XORs and 4 additions.
    Each tail byte contributes shift/XOR; each occupied 8-byte tail half
    adds 2 multiplies, rotate, XOR. The halves occur for r>=1 and r>=9.
    Finalization: 2 length XORs, 4 adds and two fmix64 calls of 8 ops.
    Calibrate issue rate in these source-equivalent units, folding in actual
    compiler lowering, index/control instructions and dependency stalls.
    """
    tail = 7.5 * n
    bodies = (payload - tail) / 16
    tail_halves = n * (15 + 7) / 16
    return 48 * bodies + 2 * tail + 4 * tail_halves + 22 * n


def kernel_seconds(n, payload, hw):
    """MurmurHash3_x64_128_kernel: one thread/key, 256 threads/block.

    Approximate throughput ramp linearly up to saturation_blocks concurrent
    grid blocks, with inactive last-block lanes discounted. Lane efficiency
    models unequal loop trips: warps run to the longest key. For uniform
    independent lengths, mean/max in a full warp is roughly (1/2)/(32/33).
    Apply this correction to useful issue throughput (body work dominates).
    Effective memory BW uses useful bytes, calibrated for irregular byte
    loads, coalescing and cache reuse; it already includes memory inefficiency.
    """
    blocks = (n + 255) // 256
    fill = min(1.0, blocks / hw.saturation_blocks) * n / (256 * blocks)
    compute = hash_operations(n, payload) / (hw.hash_gops_s * 1e9 * hw.lane_efficiency)
    # Each thread reads its key plus two uint32 metadata items, writes 2 uint64.
    memory = (payload + 24 * n) / (hw.device_gb_s * 1e9)
    return max(compute, memory) / fill


def predict(workload, hw):
    """Add consecutive stages of impl_run; no independent streams.

    cudaMalloc sizes are payload, 4*(N+1), 4*(N+1), 16*N. Approximate
    allocator cost per call for this size range with a warm context.
    The uploads copy the full packed array, N+1 offsets, but only N lengths.
    Pageable copy rates include driver staging. Same-stream kernels serialize
    and blocking D2H waits for completion. Charge exposed launch overhead
    once per launch; waiting contributes kernel time only once. Residual ROI
    synchronization latency can be calibrated independently.
    """
    n, repeats, footprint = workload
    payload = footprint - 24 * n
    upload = (payload + 4 * (n + 1) + 4 * n) / (hw.h2d_gb_s * 1e9)
    download = 16 * n / (hw.d2h_gb_s * 1e9)
    fixed = (4 * hw.device_alloc_us + 4 * hw.copy_us + hw.sync_us) * 1e-6
    launches = repeats * (hw.launch_us * 1e-6 + kernel_seconds(n, payload, hw))
    return packing_seconds(n, payload, hw) + fixed + upload + launches + download


def main():
    parser = argparse.ArgumentParser(
        description="CUDA ROI prediction with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registered input")
    parser.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    rates = [
        ("host-gb-s", 35, "host logical read + write bandwidth (GB/s)"),
        ("prefix-gkeys-s", 1.5, "single-thread prefix throughput (billion keys/s)"),
        ("h2d-gb-s", 24, "pageable host to device payload bandwidth (GB/s)"),
        ("d2h-gb-s", 20, "pageable device to host payload bandwidth (GB/s)"),
        ("device-gb-s", 300, "saturated logical kernel bandwidth (GB/s)"),
        ("hash-gops-s", 2200, "full-lane saturated hash throughput (billion source ops/s)"),
        ("saturation-blocks", 160, "grid blocks needed to reach saturated rates"),
        ("lane-efficiency", 0.52, "active lane fraction during hashing (0 to 1)"),
    ]
    costs = [
        ("pack-ns-key", 10, "host copy loop overhead (ns/key)"),
        ("host-alloc-us", 2, "host malloc overhead (us/call)"),
        ("device-alloc-us", 12, "cudaMalloc overhead (us/call)"),
        ("copy-us", 4, "cudaMemcpy setup (us/call)"),
        ("launch-us", 5, "exposed launch overhead (us/launch)"),
        ("sync-us", 1, "residual synchronized ROI boundary cost (us/ROI)"),
    ]
    for name, default, help_text in rates + costs:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in rates + costs:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " requires a finite nonnegative value")
    for name, _, _ in rates:
        if getattr(args, name.replace("-", "_")) == 0:
            parser.error("--" + name + " must be positive")
    if args.lane_efficiency > 1:
        parser.error("--lane-efficiency must be at most 1")
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed the representable prediction range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
