#!/usr/bin/env python3
"""Offline elapsed-time estimate for mg_cuda (seconds).

Evidence paths are relative to level1/mg. CMakeLists.txt builds cuda/main.cu
with cuda/impl/default.cu and NPB common support. inputs.yaml selects class-b
by default. inputs/npbparams.{S,W}.hpp and cuda/npbparams.hpp define the
interior edge in cells, LT in levels and NIT in V-cycles below. setup halves
each dimension down to two interior cells. Each array has two extra cells per
axis. All values are doubles. The class changes smoother coefficients but the
same three terms execute. The sparse random RHS does not skip stencil work.

cuda/main.cu brackets impl_run with HPCPERF_ROI_BEGIN_SYNC/END_SYNC. Host
setup, zero3, zran3, device selection/context creation precede it. Error
checking, impl_release, verification and printing follow it. All modeled
kernel/wrapper names below refer to cuda/impl/default.cu.

Timing convention: add default-stream kernel service times in program order.
For each, overlap arithmetic and global data service (roofline max). Charge
only exposed per-launch overhead, including host wrapper work; submission can
overlap a preceding kernel. Synchronous norm downloads fence all prior work.
No explicit copy stream or concurrent kernel execution. Runtime allocation
and copy latencies are exclusive of waiting for already counted GPU work.

Calibrate rates to sustained performance: GPU GB/s is effective *requested*
array bytes/s, including cache reuse, coalescing and shared-memory overhead
in the rate. Counts exclude shared scratch, cached uniform a/c coefficients
and address arithmetic. They need not equal DRAM transactions. Use pageable
host transfer rates inclusive of staging. FP64 rate counts an FMA as two;
for norm, abs and max each cost one equivalent operation. Assume the normal
launch configuration (supports 1024 threads/block, 32-thread norm block).
No occupancy simulation. Small grids and face kernels can be launch limited.
Large stencil times scale with volume and cycles; bytes dominate when ops/byte
falls below effective ops/s divided by bytes/s. Upload scales with volume once,
norm download and serial host reduction with face area twice. Defaults are
illustrative calibration inputs, independent of the build host.
"""
import argparse
import json
import math


INPUTS = {"class-s": (32, 5, 4), "class-w": (128, 7, 4), "class-b": (256, 8, 20)}
US = 1e-6
GIGA = 1e9


def kernel(hw, ops, words):
    """One launch, with useful double-word requests and FP64-equivalent ops."""
    return hw.launch_us * US + max(ops / (hw.gpu_gops * GIGA),
                                   8 * words / (hw.gpu_gbs * GIGA))


def comm3(hw, n):
    # Each axis kernel copies two opposite ghost values (2 loads + 2 stores).
    m = n + 2
    return sum(kernel(hw, 0, 4 * sites) for sites in (n*n, m*n, m*m))


def stencil(hw, n, smoother=False):
    # resid/psinv: n^2 rows prepare two 4-term shared sums across the padded
    # row. Then each interior result uses 3 weighted terms, 3 +/- operations
    # combining them with the old value, and 3 (resid) or 4 (psinv) inner adds.
    # resid reads v,u and writes r. psinv reads u and 3 central-row r entries
    # and writes u. The intermediate in-place residual has the same requests.
    prep = n*n*(n+2)
    sites = n**3
    ops = 6*prep + (10 if smoother else 9)*sites
    words = 8*prep + (5 if smoother else 3)*sites
    return kernel(hw, ops, words) + comm3(hw, n)


def restrict(hw, n):
    # rprj3_gpu, n = destination interior edge: n+1 threads per coarse row
    # prepare x1,y1 (8 loads, 6 adds). n outputs compute x2,y2 (same),
    # then read 3 central values, form 4 weighted terms (5 inner adds,
    # 4 multiplies, 3 outer adds) and store one double.
    prep = n*n*(n+1)
    return kernel(hw, 6*prep + 18*n**3, 8*prep + 12*n**3) + comm3(hw, n)


def interp(hw, n):
    # n = coarse interior edge. Each block covers a pair of coarse rows.
    # (n+2) lanes form z1,z2,z3 with 4 adds, 6 source load expressions.
    # (n+1) lanes each read 2 coarse entries and update 8 fine doubles
    # with 8 accumulations, 7 scales and 4 pair sums.
    rows = (n+1)**2
    prep, sites = rows*(n+2), rows*(n+1)
    return kernel(hw, 4*prep + 19*sites, 6*prep + 18*sites)


def cycle(hw, edges):
    # mg3P_gpu down sweep, bottom solve, ascent, then impl_run's extra resid.
    t = sum(restrict(hw, n) for n in reversed(edges[:-1]))
    for level, n in enumerate(edges):
        if level < len(edges)-1:
            t += kernel(hw, 0, (n+2)**3)  # zero3, including ghosts
        if level:
            t += interp(hw, edges[level-1]) + stencil(hw, n)
        t += stencil(hw, n, smoother=True)
    return t + stencil(hw, edges[-1])


def norm(hw, n):
    # norm2u3_gpu_kernel: one 32-lane block per interior (y,z), one load,
    # square, add, abs and max per cell. Tree has 31 add/max pairs per row.
    rows = n*n
    size = 16*rows
    gpu = kernel(hw, 4*n**3 + 2*31*rows, n**3 + 2*rows)
    download = hw.copy_us*US + size/(hw.d2h_gbs*GIGA)
    # Serial CPU loop reads two doubles, adds and compares per row. Conditional
    # max changes value 0..rows times; calibrate ns/row to the compiled loop
    # including branch behavior. Includes the source-level max even if elided.
    reduce = max(rows*hw.host_row_ns*1e-9, size/(hw.host_gbs*GIGA))
    # Host malloc can overlap norm kernel after dispatch; free follows download
    # and reduction. Scalar normalization/divide/sqrt included in host tail.
    return (hw.alloc_us*US + max(gpu, hw.host_alloc_us*US)
            + download + reduce + (hw.free_us + hw.host_tail_us)*US)


def predict(input_id, hw):
    n, levels, iterations = INPUTS[input_id]
    m = n+2
    nv = m**3
    # cuda/impl/impl.h: NM=m, LM=LT; NR integer division precedes *8.
    nr = ((nv + m*m + 5*m + 7*levels + 6)//7)*8
    # setup_gpu allocates a,c,u,v,r but uploads only a,c,u,v. Persistent
    # frees are outside. Fixed setup covers host field/coeff copies and config.
    upload_bytes = 64 + 8*(nr+nv)
    setup = ((hw.setup_us + 5*hw.alloc_us + 4*hw.copy_us)*US
             + upload_bytes/(hw.h2d_gbs*GIGA))
    edges = [2**k for k in range(1, levels+1)]
    # Launch cross-check: 4 initial resid+halo, 2 norms; each cycle has
    # 4(L-1) restriction+halo, L-1 zero, L-1 interp, 4L smoother+halo
    # and 4L residual+halo (including outer residual).
    return setup + stencil(hw, n) + iterations*cycle(hw, edges) + 2*norm(hw, n)


def main():
    parser = argparse.ArgumentParser(
        description="CUDA MG ROI prediction with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="class-b")
    parser.add_argument("--variant", choices=("default",), default="default")
    parameters = [
        ("gpu-gops", 5000, "effective FP64-equivalent GOP/s"),
        ("gpu-gbs", 800, "effective GPU array-request bandwidth, decimal GB/s"),
        ("h2d-gbs", 20, "host to device GB/s"),
        ("d2h-gbs", 18, "device to host GB/s"),
        ("host-gbs", 20, "single-core reduction read bandwidth, GB/s"),
        ("host-row-ns", 2, "CPU reduction compute ns per partial pair"),
        ("launch-us", 4, "exposed launch and dispatch overhead, us/kernel"),
        ("alloc-us", 10, "device allocation us/call"),
        ("free-us", 8, "device free us/call"),
        ("copy-us", 3, "fixed synchronous copy overhead, us/call"),
        ("host-alloc-us", 1, "host temporary allocation us/norm"),
        ("host-tail-us", 1, "host free and scalar finalization us/norm"),
        ("setup-us", 1, "host setup and fixed ROI bookkeeping us/run"),
    ]
    for name, default, help_text in parameters:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in parameters:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (name.endswith(("gbs", "gops")) and value == 0):
            parser.error("invalid value for --" + name)
    seconds = predict(args.input, args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("prediction exceeds numeric range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
