#!/usr/bin/env python3
"""Time model, step F (README, "Target model"): predict kernel and ROI times from a record's counters
and the platform peaks, one term at a time, and report how each term changes the error.

    time_model.py RECORDS.jsonl [--detail]      (records from record.py --list)

Levels (each adds to the one before):
  F0  plain roofline per kernel shape: max(FLOP / pi_precision, DRAM_cold / beta_DRAM)
  F1  every resource: FP64 / FMA / MUFU pipes, issue, L1, shared, L2, DRAM (the ROI's DRAM bytes from
      the range pass, split over the shapes in proportion to their flushed-cache DRAM bytes), atomics
  F2  divided by u, the share of the SMs a launch keeps busy: with W = grid / (SMs x resident blocks per
      SM, the smallest of ncu's occupancy limits), u = min(grid, SMs) / SMs when W < 1 (one block: 1/148;
      low occupancy on every SM is not idle SMs, it is left to eps) and W / ceil(W) when W >= 1 (tail wave)
  F3  block dispatch as one more resource (grid x the per-block cost of empty launches, which overlaps
      with execution, so it enters the max, not the sum) + t0, the device time of an empty one-block
      launch (the part that does not overlap)
  F4  ROI: per segment between blocking calls max(launches x host launch cost, sum of kernel times)
      + blocking calls x their latency + host time outside CUDA calls + copies
  F5  F4 with each kernel's time divided by its eps, taken from the OTHER inputs of the same benchmark
      (time-weighted per kernel name): the error of carrying the attained efficiency to a new size
eps = predicted (F3) / measured, per kernel shape; F0-F4 use eps = 1. Peaks are the attainable values of
microbench/peaks.cu (the record's platform block), never datasheet numbers.

Not a no-run prediction: every level takes the input's OWN counters (ncu kernels pass: per-launch instructions,
pipes, L1 / L2 / flushed DRAM bytes, shared-memory wavefronts, atomics, occupancy limits, grid; F1+ the range
pass's DRAM bytes of the input) and its own nsys structure (launches, syncs, copies), and F4 / F5 add its own
measured host time outside CUDA calls (segments.outside_s). Each output row lists these in "from_target_run".
roi_model.py is the Level 1 ROI model that replaces the range pass and the measured host time.
"""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict

SYNC_US = 8.7          # an in-code cudaDeviceSynchronize between launches: loop_gap.cu's per-iteration gap of a
                       # launch + synchronize loop beyond the device time, i.e. incl. the relaunch (B200, 2026-11-03: 8.66)
SYNC_IDLE_US = 1.69    # cuCtxSynchronize on an idle GPU, microbench/sync_cost.cu (B200, 2026-11-03): the markers'
                       # END_SYNC, after which nothing is relaunched inside the window
SMALL_D2H_US = 20.8    # 4-byte cudaMemcpy D2H inside a loop, microbench/loop_gap.cu


FROM_TARGET = ["ncu kernels pass: per-launch counters and launch shape of every kernel shape",
               "ncu range pass: the ROI's DRAM bytes (F1-F5)",
               "nsys: launches, synchronizing calls, memcpy calls, copy bytes",
               "segments.outside_s: host time outside CUDA calls of the profiled run (F4, F5)"]


def peaks_of(rec):
    pk = rec["platform"]["peaks"]
    dev = rec["platform"]["peaks_device"]
    g = lambda k: pk[k]["value"]
    sms, clk = dev["sms"], dev["sm_clock_khz"] * 1e3
    return {
        "fp64": g("fp64_flops"), "fp32": g("fp32_flops"), "fp16": g("fp16_flops"),
        "fma_inst": g("fp32_flops") / 64,               # warp FFMA per second (32 lanes x 2 FLOP)
        "fp64_inst": g("fp64_flops") / 64,
        "xu_inst": g("mufu_rsqrt") / 32,
        "issue": 4 * sms * clk,                          # one warp instruction per SMSP per cycle
        "sms": sms,
        "l1": g("l1_read_bw"), "smem_wavefronts": sms * clk, "l2": g("l2_read_bw"),
        "dram_read": g("dram_read_bw"), "dram_write": g("dram_write_bw"),
        "atomic": g("atomic_global_distinct"),
        "launch_host_s": g("launch_host_cost") * 1e-6,
        "t0_grid": sorted((int(k.split("grid")[1]), v["value"] * 1e-6) for k, v in pk.items() if k.startswith("kernel_cost_grid")),
        "h2d": g("h2d_pageable_bw"), "d2h": g("d2h_pageable_bw"),
    }


def launch_costs(t0_grid):
    """(t0, seconds per block): the one-block empty launch, and the slope of the empty-launch time over
    the grid sizes of at least one block per SM (block dispatch rate)."""
    (g_a, v_a), (g_b, v_b) = t0_grid[1], t0_grid[-1]
    return t0_grid[0][1], (v_b - v_a) / (g_b - g_a)


def utilization(grid, pl, sms):
    """Share of the SMs a launch keeps busy (F2). ncu's waves_per_sm is rounded to 0.01 (one block reads
    0.0), so the waves are recomputed from the grid and the occupancy limits."""
    lim = [pl.get(k) for k in ("occ_limit_blocks", "occ_limit_registers", "occ_limit_shared_mem", "occ_limit_warps")]
    per_sm = min([x for x in lim if x]) if any(lim) else 1
    waves = grid / (sms * per_sm)
    if waves < 1:
        return min(grid, sms) / sms
    return waves / math.ceil(waves)


def resources(pl, pk, dram_share):
    """Seconds per launch on every resource (F1), from the per-launch counters."""
    g = lambda k: pl.get(k) or 0.0
    return {
        "fp64": g("inst_pipe_fp64") / pk["fp64_inst"],
        "fma": g("inst_pipe_fma") / pk["fma_inst"],
        "xu": g("inst_pipe_xu") / pk["xu_inst"],
        "issue": g("inst") / pk["issue"],
        "l1": g("l1_B") / pk["l1"],
        "smem": g("smem_wavefronts") / pk["smem_wavefronts"],
        "l2": g("l2_B") / pk["l2"],
        "dram": dram_share * (g("dram_read_B") / pk["dram_read"] + g("dram_write_B") / pk["dram_write"]),
        "atomic": 32 * (g("atom_global") + g("red_global")) / pk["atomic"],
    }


def predict(rec):
    pk = peaks_of(rec)
    work = rec["implementation"]["work"]
    shapes = [s for s in work["shapes"] if s.get("per_launch") and s.get("launches")]
    rng = work.get("range") or {}
    cold = sum(s["launches"] * ((s["per_launch"].get("dram_read_B") or 0) + (s["per_launch"].get("dram_write_B") or 0))
               for s in shapes)
    real = (rng.get("dram_read_B") or 0) + (rng.get("dram_write_B") or 0)
    share = real / cold if cold else 0.0                 # range DRAM over the flushed-cache sum (<= 1 with reuse)
    out = []
    for s in shapes:
        pl = s["per_launch"]
        f0 = max((pl.get("flop_fp64") or 0) / pk["fp64"] + (pl.get("flop_fp32") or 0) / pk["fp32"]
                 + (pl.get("flop_fp16") or 0) / pk["fp16"],
                 ((pl.get("dram_read_B") or 0) + (pl.get("dram_write_B") or 0)) / pk["dram_read"])
        res = resources(pl, pk, share)
        bound = max(res, key=res.get)
        f1 = res[bound]
        u = utilization(s["grid"], pl, pk["sms"])
        f2 = f1 / u
        t0, per_block = launch_costs(pk["t0_grid"])
        dispatch = s["grid"] * per_block
        if dispatch > f2:
            bound = "block_dispatch"
        f3 = max(f2, dispatch) + t0
        meas = s["nsys_time_s"] / s["launches"] if s.get("nsys_time_s") else None
        out.append({"kernel": s["kernel"], "grid": s["grid"], "block": s["block"], "launches": s["launches"],
                    "measured_s": meas, "F0": f0, "F1": f1, "F2": f2, "F3": f3, "bound": bound, "u": u,
                    "eps": f3 / meas if meas else None})
    return out, pk, share


def roi(rec, kern, pk, eps=None):
    """F0-F3 ROI = sum of kernel times; F4 adds the critical path of the segments; with `eps`
    ({kernel name: eps}) the kernel times of F4 are divided by it (F5)."""
    st = rec["implementation"]["structure"]
    seg = st.get("segments") or {}
    o = {lvl: sum(k[lvl] * k["launches"] for k in kern) for lvl in ("F0", "F1", "F2", "F3")}
    if eps is not None:
        if any(k["kernel"] not in eps for k in kern):
            return None
        dev = sum(k["F3"] / eps[k["kernel"]] * k["launches"] for k in kern)
    else:
        dev = o["F3"]
    host_issue = (st.get("launches") or 0) * pk["launch_host_s"]
    # the device work and the host issue overlap; each blocking call adds its latency
    n_sync = st.get("sync_calls") or 0
    n_memcpy = st.get("memcpy_calls") or 0
    blocking = n_sync * SYNC_US * 1e-6 + n_memcpy * SMALL_D2H_US * 1e-6
    copies = sum((c.get("bytes") or 0) / (pk["h2d"] if d == "h2d" else pk["d2h"])
                 for d, c in (st.get("copies") or {}).items())
    outside = seg.get("outside_s") or 0.0
    o["F4"] = max(host_issue, dev) + blocking + copies + outside
    return o["F4"] if eps is not None else o


def eps_by_kernel(items):
    """{kernel name: sum F3 x launches / sum measured x launches} over the given (record, kernels)."""
    num, den = defaultdict(float), defaultdict(float)
    for _, kern in items:
        for k in kern:
            if k["measured_s"]:
                num[k["kernel"]] += k["F3"] * k["launches"]
                den[k["kernel"]] += k["measured_s"] * k["launches"]
    return {n: num[n] / den[n] for n in num if den[n] > 0 and num[n] > 0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records")
    p.add_argument("--detail", action="store_true", help="every kernel shape, not only the summary")
    a = p.parse_args()
    rows, done = [], []
    with open(a.records) as f:
        for line in f:
            rec = json.loads(line)
            if rec["missing"] or not rec["implementation"]["work"]:
                continue
            kern, pk, share = predict(rec)
            done.append((rec, kern, pk, share))
    by = defaultdict(list)
    for rec, kern, _, _ in done:
        by[rec["key"]["benchmark"]].append((rec, kern))
    for rec, kern, pk, share in done:
            others = [x for x in by[rec["key"]["benchmark"]] if x[0] is not rec]
            o = roi(rec, kern, pk)
            o["F5"] = roi(rec, kern, pk, eps_by_kernel(others)) if others else None
            meas = rec["outcome"]["roi_s"]
            ktime = sum(k["measured_s"] * k["launches"] for k in kern if k["measured_s"])
            row = {"benchmark": rec["key"]["benchmark"], "input_id": rec["key"]["input_id"], "roi_s": meas,
                   "kernel_s": ktime, "dram_share": share, "from_target_run": FROM_TARGET,
                   **{f"err_{l}": (o[l] / meas - 1) if o[l] is not None else None for l in o},
                   "kernel_err_F3": (sum(k["F3"] * k["launches"] for k in kern) / ktime - 1) if ktime else None,
                   "bounds": dict(sorted(((b, round(sum(k["measured_s"] * k["launches"] for k in kern if k["bound"] == b) / ktime, 3))
                                          for b in {k["bound"] for k in kern}), key=lambda kv: -kv[1])) if ktime else None}
            if a.detail:
                row["kernels"] = kern
            rows.append(row)
            print(json.dumps(row))
    if rows:
        summ = {l: statistics.median(abs(r[f"err_{l}"]) for r in rows) for l in ("F0", "F1", "F2", "F3", "F4")}
        f5 = [abs(r["err_F5"]) for r in rows if r["err_F5"] is not None]
        print(json.dumps({"summary": "median |ROI error|; F0-F4 with eps = 1, F5 with eps from the other inputs",
                          "inputs": len(rows), **summ, "F5": statistics.median(f5) if f5 else None,
                          "F5_inputs": len(f5), "F5_max": max(f5) if f5 else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
