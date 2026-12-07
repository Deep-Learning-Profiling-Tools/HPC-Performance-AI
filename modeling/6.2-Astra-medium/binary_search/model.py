#!/usr/bin/env python3
"""Wall time of binary_search's CUDA ROI, in seconds. No runtime dependencies.

Evidence (paths relative to level1/binary_search): inputs.yaml registers the
three (elements, repeat) pairs below. CMakeLists.txt links binary_search_<v>_cuda
from cuda/main.cu and cuda/impl/<v>.cu; cuda/impl/impl.h defaults Real_t to
float. main asserts 8-byte size_t. Its keys are a[i]=i, exactly representable
on these tiers. Queries are rand()%n, n=elements-1, Q=2*elements. We approximate
ranks as independent uniform integers 0..n-1, ignoring PRNG and modulo bias.

main's HPCPERF_ROI_BEGIN_SYNC / END_SYNC bracket impl_run. Host allocation,
generation, correction, result poison and context initialization precede it.
Error checking, impl_release, golden capture and verify follow it. The four
impl_run bodies use one default stream: three cudaMalloc calls, two cudaMemcpy
uploads, repeat kernel launches, one blocking result download. No independent
streams or host computation to overlap. Host submission costs are additive
effective overheads on the critical path (all registered repeats are one).
Pageable posix_memalign buffers motivate calibrating end-to-end copy bandwidth
including host staging; charge fixed API cost separately. The download drains
the kernel, so its wait is already in kernel time.

All machine defaults are illustrative, not benchmark measurements. Calibrate
allocation, copy, launch and residual ROI overhead on the target host/runtime;
use sustained device rates for the actual access mix. The kernel roof is the
maximum of operation issue, cache-sector service and DRAM service times. These
resources can pipeline across warps. Effective rates absorb incomplete latency
hiding of dependent probes, compiler lowering, divergence and occupancy.
Small arrays can reuse many sectors; at fixed cache capacity large arrays put
more random leaf probes on DRAM. Transfer time grows linearly with elements;
search depth grows logarithmically. A slow host link can dominate even a
cache-resident search. The estimates describe adequate device memory capacity.
"""

import argparse
import json
import math

INPUTS = {"n262144-r1": (262144, 1), "n2097152-r1": (2097152, 1),
          "n8388608-r1": (8388608, 1)}
VARIANTS = ("bs1", "bs2", "bs3", "bs4")
WARP = 32
BLOCK = 256
SECTOR = 32  # illustrative transaction granule, bytes


def probe_counts(elements, variant):
    """Expected key loads per query at each depth, from kernel_BS[2/3/4].

    E=2^d, n=E-1. BS1 halves n intervals, with one leaf (rank 0)
    at depth d-1 and all others at d. BS2..4 start at k=E/2 and
    test d bits. Only rank E-2 makes BS2's final candidate n, skipping
    that load. BS3/4 read the sentinel there. Thus BS1/2 have [d-1,d]
    loads/query, BS3/4 exactly d. Every key load has one key comparison.
    """
    depth = (elements - 1).bit_length()
    probes = [1.0] * depth
    if variant in ("bs1", "bs2"):
        probes[-1] -= 1 / (elements - 1)
    return probes


def issue_work(elements, variant, probes):
    """Approximate issued lane-operation equivalents per launch, not SASS.

    Each full warp issues a loop step even for a rare inactive lane. Count
    common index/bounds work, query load and result store as five operations.
    BS1: each round has width, test, halve, add, key load, compare and update
    (assume predicated bound updates counted as two); one final loop test.
    BS2..4: initial load/compare/select, then shift/test/OR, range test,
    load/compare/update. BS3/4 additionally select the clamped index.
    Count a shift, test and increment per nbits iteration, final shift/test
    and subtract/shift to form k. BS4 executes that setup with one active
    lane per block, still consuming one warp issue slot per instruction.
    It also tests lid, stores k once/block and broadcasts a shared load
    once/warp (logical shared bytes 8 per block written, 8 per lane read).
    Its barrier service is accounted for separately.
    """
    q = 2 * elements
    d = len(probes)
    base = 5
    if variant == "bs1":
        return q * (base + 8 * d + 1)
    setup = 3 * d + 4
    loop = 7 if variant == "bs2" else 8
    search = base + 3 + loop * (d - 1) + 2  # terminating shift/test
    if variant == "bs4":
        return q * (search + 2) + (q // BLOCK) * WARP * (setup + 1)
    return q * (search + setup)


def memory_traffic(elements, probes, cache_bytes):
    """Return (cache service bytes, DRAM bytes) per launch.

    Logical bytes = Q*(4+8+4*sum(probes)). Query loads and result stores
    coalesce. At depth j there are about 2^j equiprobable probe locations;
    cap by the number of sectors in a. For S possible sectors, the expected
    distinct count in a warp is S*(1-(1-p/S)^32) for lane participation p.
    Ignore correlations in the rare skipped load. Count one sector per
    distinct request at the cache interface (ignores private-cache filtering).

    Cache approximation: reserve a calibrated effective capacity for keys
    after streaming interference. Hot upper levels take priority. Estimate
    cumulative unique footprint by summing level footprints capped at array
    size. For the current level use min(1, capacity/footprint) as a residency
    fraction. Charge at least one cold fetch per touched sector at that level;
    this neglects cross-level sharing of compulsory fills and upload warmth.
    No write allocate for streaming stores. Bounds per level: compulsory
    (cold level) to one DRAM sector per coalesced request.
    """
    q = 2 * elements
    stream = q * (4 + 8)
    cache = dram = float(stream)
    array_sectors = elements * 4 // SECTOR
    footprint = 0
    for j, p in enumerate(probes):
        sectors = min(2**j, array_sectors)
        distinct = sectors * (1 - (1 - p / sectors)**WARP)
        requests = (q // WARP) * distinct
        footprint = min(array_sectors, footprint + sectors)
        resident = min(1.0, cache_bytes / (SECTOR * footprint))
        cold = min(requests, sectors)
        cache += SECTOR * requests
        dram += SECTOR * (cold + (requests - cold) * (1 - resident))
    return cache, dram


def kernel_seconds(elements, variant, hw):
    probes = probe_counts(elements, variant)
    cache, dram = memory_traffic(elements, probes, hw.cache_mib * 2**20)
    issue = issue_work(elements, variant, probes) / (hw.gops * 1e9)
    service = max(issue, cache / (hw.cache_gbs * 1e9),
                  dram / (hw.dram_gbs * 1e9))
    # One __syncthreads per full bs4 block. Use effective exposed cost
    # amortized across concurrent blocks, in ns/block, not single-CTA latency.
    blocks = 2 * elements // BLOCK
    return service + (blocks * hw.barrier_ns * 1e-9 if variant == "bs4" else 0)


def predict(elements, repeat, variant, hw):
    q = 2 * elements
    upload = 4 * (elements + q) / (hw.h2d_gbs * 1e9)
    download = 8 * q / (hw.d2h_gbs * 1e9)
    api = (3 * hw.alloc_us + 3 * hw.copy_us + repeat * hw.launch_us
           + hw.host_us) * 1e-6
    return api + upload + repeat * kernel_seconds(elements, variant, hw) + download


def main():
    parser = argparse.ArgumentParser(
        description="CUDA binary_search ROI prediction; all hardware defaults are illustrative.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="n8388608-r1", help="registered input")
    parser.add_argument("--variant", choices=VARIANTS, default="bs1", help="linked CUDA implementation")
    rates = {
        "h2d-gbs": (24, "effective pageable upload GB/s"),
        "d2h-gbs": (22, "effective pageable download GB/s"),
        "dram-gbs": (800, "sustained device DRAM GB/s"),
        "cache-gbs": (3000, "sustained cache-sector service GB/s"),
        "gops": (3500, "billions of issued lane-operation equivalents/s"),
    }
    costs = {
        "cache-mib": (8, "effective cache capacity for key sectors in MiB"),
        "alloc-us": (12, "microseconds per device allocation"),
        "copy-us": (4, "fixed microseconds per cudaMemcpy"),
        "launch-us": (5, "fixed microseconds per kernel launch"),
        "host-us": (1, "total residual ROI host bookkeeping and sync overhead in microseconds"),
        "barrier-ns": (1, "exposed barrier nanoseconds per bs4 block"),
    }
    for name, (value, units) in {**rates, **costs}.items():
        parser.add_argument("--" + name, type=float, default=value, help=units)
    args = parser.parse_args()
    for name in (*rates, *costs):
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (name in rates and value == 0):
            parser.error("invalid hardware parameter --" + name)
    seconds = predict(*INPUTS[args.input], args.variant, args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware settings exceed numeric range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
