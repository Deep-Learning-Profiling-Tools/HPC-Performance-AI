#!/usr/bin/env python3
"""Offline elapsed-time model for one AES-256 ECB CUDA ROI.

Evidence paths are relative to level1/aes. CMakeLists.txt builds aes_cuda
from cuda/main.cc, common/aes_benchmark.cc and cuda/impl/default.cu.
inputs.yaml registers one GPU and the three generated inputs below. Sizes
are binary MiB. Rates use decimal billions per second.

cuda/main.cc brackets one impl_run with HPCPERF_ROI_BEGIN_SYNC/END_SYNC.
Initialize (generation, key loading, output allocation and poisoning) and
cudaFree(0) precede it. CheckDeviceErrors, impl_release, capture, Verify and
Cleanup follow it. The single default-stream launch follows all three uploads.
The synchronous D2H copy waits for the kernel and returns the host result.
Its wait is already represented by the kernel time. Assume no inter-stage
overlap. Within the kernel use the largest resource service time (roofline).

Calibration: use warm-context cudaMalloc latency and cudaMemcpy intercepts
and directional slopes for pageable host buffers. Effective kernel rates
should reflect the compiled code, its occupancy, cache behavior and the
dependencies between rounds. All shipped coefficients are illustrative.
At fixed rates the allocation, key expansion, table uploads and call overhead
are amortized as plaintext grows. The kernel and bulk copies scale linearly:
compare the kernel seconds/byte with 1/B_h2d + 1/B_d2h to assess whether
accelerating encryption or the host link would save more elapsed time.
"""

import argparse
import json
import math
from typing import NamedTuple


class Workload(NamedTuple):
    plaintext_mib: int
    key_bytes: int
    gen_seed: int  # identifies the generated input; generation precedes timing


INPUTS = {
    "plaintext-8mib": Workload(8, 32, 20260839),
    "plaintext-64mib": Workload(64, 32, 20260895),
    "plaintext-192mib": Workload(192, 32, 20261023),
}
EXPANDED_BYTES = 60 * 4
SBOX_BYTES = 256


def expansion_seconds(key_bytes, host_gops):
    """ExpandKey in cuda/impl/default.cu, single-thread source-work proxy.

    Pack 8 words, generate words 8..59 by recurrence (52 XORs). Indices
    8,16,...,56 rotate, substitute and mix Rcon; 12,20,...,52 substitute.
    BytesToWord costs 3 shifts + 3 adds; WordToBytes 4 masks + 3 shifts.
    Count four S-box reads per SubWord and one shift/XOR pair per Rcon.
    The effective host rate absorbs loop, cache and stack costs, byte moves,
    Rcon loads and compiler folding. The serial schedule fits in cache.
    """
    initial_words = key_bytes // 4
    pack, unpack = 6, 7
    rotate, subword = unpack + pack, unpack + 4 + pack
    ops = initial_words * pack + (60 - initial_words) + 7 * (rotate + 2) + 13 * subword
    return ops / (host_gops * 1e9)


def kernel_seconds(nbytes, hw):
    """aes_cuda in cuda/impl/default.cu; grid = N/1024 CTAs of 64 threads.

    Each lane handles one 16-byte state. There are 15 AddRoundKeyGpu,
    14 SubBytesGpu/ShiftRowsGpu and 13 MixColumnsGpu calls per state.
    ShiftRows permutes 16 register bytes; assume compiler register renaming.
    MixColumns processes 16 bytes per call, each with mask, shift, compare,
    a conditional reduction XOR, and four output XORs. p in [0,1] counts
    useful reductions (half expected for random bytes). Predication, warp
    divergence, addressing, register moves and loop issue affect the effective
    integer rate; the counts are lane operations, not native instructions.

    Table demand per state: 240 uniform key byte reads, 224 indexed S-box
    byte reads. Use aggregate logical lane-lookups/s for the combined mix;
    calibrate with this access pattern to include broadcast and serialization.
    Assume these 496 unique bytes stay cached after a single cold fill.
    Device DRAM service approximates one read and one write of the in-place
    text. The traffic multiplier permits extra transactions from stride-16
    lane accesses or spills. Use 1 for ideal reuse. Sustained rates assume
    the registered grids (at least 8192 CTAs) supply sufficient parallelism.
    """
    states = nbytes // 16
    key_reads = 15 * 16
    sbox_reads = 14 * 16
    ops_per_state = key_reads + 13 * 16 * (3 + hw.high_bit_fraction + 4)
    arithmetic = states * ops_per_state / (hw.gpu_gops * 1e9)
    lookups = states * (key_reads + sbox_reads) / (hw.table_glookups * 1e9)
    dram_bytes = 2 * nbytes * hw.traffic_factor + EXPANDED_BYTES + SBOX_BYTES
    return max(arithmetic, lookups, dram_bytes / (hw.dram_gbs * 1e9))


def roi_seconds(workload, hw):
    """Sum impl_run stages. Allocation sizes in bytes: N, 240, 256."""
    nbytes = workload.plaintext_mib << 20
    alloc = 3 * hw.malloc_us * 1e-6
    host = expansion_seconds(workload.key_bytes, hw.host_gops)
    upload = 3 * hw.copy_us * 1e-6 + (nbytes + EXPANDED_BYTES + SBOX_BYTES) / (hw.h2d_gbs * 1e9)
    launch = hw.launch_us * 1e-6
    download = hw.copy_us * 1e-6 + nbytes / (hw.d2h_gbs * 1e9)
    return alloc + host + upload + launch + kernel_seconds(nbytes, hw) + download


def main():
    parser = argparse.ArgumentParser(
        description="AES CUDA ROI model. Hardware defaults are illustrative, unmeasured assumptions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", choices=INPUTS, default="plaintext-8mib", help="registered input ID")
    parser.add_argument("--variant", choices=["default"], default="default", help="aes_cuda implementation")
    rates = {
        "host-gops": (1.0, "host key expansion, billion source operations/s"),
        "gpu-gops": (4000.0, "device integer throughput, billion lane operations/s"),
        "table-glookups": (1500.0, "cached table throughput, billion logical byte lookups/s"),
        "dram-gbs": (800.0, "sustained device DRAM bandwidth, GB/s"),
        "h2d-gbs": (20.0, "pageable host-to-device bandwidth, GB/s"),
        "d2h-gbs": (20.0, "pageable device-to-host bandwidth, GB/s"),
    }
    overheads = {
        "malloc-us": (10.0, "mean device allocation latency, us/call"),
        "copy-us": (3.0, "fixed transfer overhead, us/call"),
        "launch-us": (5.0, "fixed kernel launch overhead, us/launch"),
    }
    for name, (default, help_text) in {**rates, **overheads}.items():
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    parser.add_argument("--high-bit-fraction", type=float, default=0.5,
                        help="fraction of MixColumns input bytes with high bit set [0,1]")
    parser.add_argument("--traffic-factor", type=float, default=1.0,
                        help="device text traffic relative to ideal read+write (>=1)")
    hw = parser.parse_args()
    for name, value in vars(hw).items():
        if isinstance(value, float) and (not math.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} requires a finite nonnegative value")
    for name in rates:
        if getattr(hw, name.replace("-", "_")) == 0:
            parser.error(f"--{name} must be positive")
    if hw.high_bit_fraction > 1 or hw.traffic_factor < 1:
        parser.error("high-bit fraction must be <= 1 and traffic factor >= 1")
    seconds = roi_seconds(INPUTS[hw.input], hw)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters give a prediction outside the supported numeric range")
    print(json.dumps({"input": hw.input, "variant": hw.variant, "predicted_seconds": seconds}))


if __name__ == "__main__":
    main()
