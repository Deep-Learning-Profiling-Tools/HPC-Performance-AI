#!/usr/bin/env bash
# Self-tests for tools/modeling. CPU only: synthetic raw runs (run_meta.txt, timers, a hand-made
# trace.sqlite with the nsys export tables the tools read); no GPU, no nsys, no build tree.
#
#   bash tools/modeling/tests/run_all.sh
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$(cd "$HERE/.." && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
export TOOLS TMP
export PYTHONDONTWRITEBYTECODE=1

pass=0; failn=0
ok()   { echo "ok   $*"; pass=$((pass+1)); }
bad()  { echo "FAIL $*"; failn=$((failn+1)); }
# the login shell on this site prints lmod noise on every subshell
noise() { /usr/bin/grep -viE 'lua|posix|traceback|no file|no field|in function|main chunk|in \?'; }
# a python check prints ALLOK or the list of what failed
pycheck() {   # pycheck <label> ; python source on stdin
    local label="$1" res
    res="$(python3 - 2>&1 | noise | tail -5)"
    if [ "$res" = "ALLOK" ]; then ok "$label"; else bad "$label: $(echo "$res" | tr '\n' ' ')"; fi
}

# ---------------------------------------------------------------------------- fixtures
# One process (pid 100), times in ns. Level 3 run "anchor": application timer 100 ns, 2 steps.
#   kernels  setup [100,200] (once: not the loop kernel), loopk [910,930] [990,1000] -> window [900,1000]
#   memcpy   [925,945] h2d 64 B: 5 ns under a kernel, 15 ns not
#   runtime  cudaStreamSynchronize [900,910] (GPU idle), driver cuMemcpyAsync [945,965] (GPU idle)
#   idle outside any CUDA call: [965,990]
#   samples  950 libmpi | 970 libapp | 980 libcupti | 985 libapp + libmpi (MPI wins)
# Expected over W = 100: kernel .30, copy .15, launch_sync .10, mpi .20 + 25/300, cpu 25/300, profiler 25/300.
python3 - <<'PY' 2>&1 | noise
import json, os, sqlite3
TMP = os.environ["TMP"]
P = 100 << 24

def run(path, meta, timers=None, sampled=False, nvtx=(), kernels=None, runtime=True, memcpy=True):
    os.makedirs(os.path.join(path, "prof"), exist_ok=True)
    with open(os.path.join(path, "run_meta.txt"), "w") as f:
        f.write("".join(f"{k}={v}\n" for k, v in meta.items()))
    for sub, t in (timers or {}).items():
        os.makedirs(os.path.join(path, sub), exist_ok=True)
        json.dump(t, open(os.path.join(path, sub, "app_timer.json"), "w"))
    db = sqlite3.connect(os.path.join(path, "prof", "trace.sqlite"))
    db.execute("create table StringIds (id integer primary key, value text)")
    names = ["void loopk<int>(float*)", "setup", "cudaStreamSynchronize", "cuMemcpyAsync",
             "/usr/lib/libmpi.so.40", "/opt/app/libapp.so", "/opt/nsys/libcupti.so", "hpcperf:exclude"]
    db.executemany("insert into StringIds values (?, ?)", list(enumerate(names, 1)))
    db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, globalPid int, demangledName int, "
               "gridX int, gridY int, gridZ int, blockX int, blockY int, blockZ int, registersPerThread int, "
               "staticSharedMemory int, dynamicSharedMemory int, streamId int)")
    for s, e, n in kernels or [(100, 200, 2), (910, 930, 1), (990, 1000, 1)]:
        db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?,?,4,1,1,128,1,1,32,0,1024,7)", (s, e, P, n))
    if memcpy:
        db.execute("create table CUPTI_ACTIVITY_KIND_MEMCPY (start int, end int, globalPid int, copyKind int, bytes int)")
        db.execute("insert into CUPTI_ACTIVITY_KIND_MEMCPY values (925, 945, ?, 1, 64)", (P,))
    if runtime:
        db.execute("create table CUPTI_ACTIVITY_KIND_RUNTIME (start int, end int, globalTid int, nameId int)")
        db.executemany("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?,?,?,?)",
                       [(900, 910, P + 1, 3), (945, 965, P + 2, 4)])
    if sampled:
        db.execute("create table COMPOSITE_EVENTS (id int, start int, globalTid int)")
        db.execute("create table SAMPLING_CALLCHAINS (id int, module int, stackDepth int)")
        for sid, st, mods in [(1, 950, [5]), (2, 970, [6]), (3, 980, [7]), (4, 985, [6, 5])]:
            db.execute("insert into COMPOSITE_EVENTS values (?,?,?)", (sid, st, P + 1))
            for depth, m in enumerate(mods):
                db.execute("insert into SAMPLING_CALLCHAINS values (?,?,?)", (sid, m, depth))
    if nvtx:
        db.execute("create table NVTX_EVENTS (start int, end int, globalTid int, eventType int, text text, textId int)")
        db.executemany("insert into NVTX_EVENTS values (?,?,?,59,?,?)", [(s, e, P + 1, t, tid) for s, e, t, tid in nvtx])
    db.commit()

base = {"schema": "hpcperf-timing-raw-2", "level": 3, "app": "fake", "case": "c", "nvtx_roi": "-", "status": "ok"}
timers = {"clean.0": {"steps": 2, "wall_s": 1e-7}, "prof": {"steps": 2, "wall_s": 1e-7}}
run(f"{TMP}/anchor", dict(base, run_id="anchor"), timers, sampled=True)
run(f"{TMP}/unsampled", dict(base, run_id="unsampled"), timers)
# Level 1: ROI [0,100] with an exclude [40,60] (text through StringIds); kernels [10,30] [50,55] [70,90]
run(f"{TMP}/roi", dict(base, level=1, run_id="roi"), None, nvtx=[(0, 100, "hpcperf:roi", None), (40, 60, None, 8)],
    kernels=[(10, 30, 1), (50, 55, 1), (70, 90, 1)], runtime=False, memcpy=False)
# Level 3 with the application's own NVTX range (WarpX-like): Evolve [0,100]
run(f"{TMP}/named", dict(base, run_id="named", nvtx_roi="Evolve"), timers, nvtx=[(0, 100, "Evolve", None)],
    kernels=[(10, 30, 1), (50, 55, 1), (70, 90, 1)], runtime=False, memcpy=False)
# no trace: a clean-only run
os.makedirs(f"{TMP}/notrace", exist_ok=True)
open(f"{TMP}/notrace/run_meta.txt", "w").write("level=3\napp=fake\ncase=c\nrun_id=notrace\n")
# --latest selection: newest status=ok run with a trace, per app/case
for rid, status, trace in [("20260101T000000Z-1", "ok", True), ("20260301T000000Z-1", "ok", True),
                           ("20260401T000000Z-1", "prof_failed", True), ("20260501T000000Z-1", "ok", False)]:
    d = f"{TMP}/repo/build/timing/level3/fake/c/{rid}"
    if trace:
        run(d, dict(base, run_id=rid, status=status), timers)
    else:
        os.makedirs(d)
        open(f"{d}/run_meta.txt", "w").write(f"level=3\napp=fake\ncase=c\nrun_id={rid}\nstatus={status}\n")
PY

echo "=== 1: interval arithmetic"
pycheck "1a: merge / intersect / subtract / tail on overlapping, adjacent, contained and empty intervals" <<'PY'
import os, sys
sys.path.insert(0, os.environ["TOOLS"])
import trace_lib as T
bad = []
def eq(label, got, want):
    if got != want: bad.append(f"{label}: {got} != {want}")
eq("merge", T.merge([[5, 7], [1, 3], [3, 4], [2, 2], [6, 6], [0, 10]]), [[0, 10]])
eq("merge adjacent", T.merge([[1, 3], [3, 4], [6, 8], [7, 7]]), [[1, 4], [6, 8]])
eq("intersect", T.intersect([[0, 10], [20, 30]], [[5, 25]]), [[5, 10], [20, 25]])
eq("subtract", T.subtract([[0, 10], [20, 30]], [[2, 4], [8, 22], [29, 40]]), [[0, 2], [4, 8], [22, 29]])
eq("subtract none", T.subtract([[0, 10]], []), [[0, 10]])
eq("tail across segments", T.tail([[0, 40], [60, 100]], 50), [[30, 40], [60, 100]])
eq("tail longer than all", T.tail([[0, 10]], 99), [[0, 10]])
eq("length", T.length([[0, 40], [60, 100]]), 80)
print("ALLOK" if not bad else "\n".join(bad))
PY

echo "=== 2: windows"
pycheck "2a: loop_anchor (dominant loop kernel, not the larger once-only kernel), roi_markers minus exclude, nvtx_range" <<'PY'
import os, sys
sys.path.insert(0, os.environ["TOOLS"]); TMP = os.environ["TMP"]
import trace_lib as T
bad = []
P = 100
w, s = T.Run(f"{TMP}/anchor").windows()
if (w, s) != ({P: [[900, 1000]]}, "loop_anchor"): bad.append(f"anchor {w} {s}")
w, s = T.Run(f"{TMP}/roi").windows()
if (w, s) != ({P: [[0, 40], [60, 100]]}, "roi_markers"): bad.append(f"roi {w} {s}")
w, s = T.Run(f"{TMP}/named").windows()
if (w, s) != ({P: [[0, 100]]}, "nvtx_range"): bad.append(f"named {w} {s}")
print("ALLOK" if not bad else "\n".join(bad))
PY
pycheck "2b: --latest picks the newest status=ok run with a trace; a run without a trace is an error" <<'PY'
import os, sys
sys.path.insert(0, os.environ["TOOLS"]); TMP = os.environ["TMP"]
import trace_lib as T
bad = []
T.REPO = f"{TMP}/repo"
got = [os.path.basename(d) for d in T.latest_runs(3)]
if got != ["20260301T000000Z-1"]: bad.append(f"latest {got}")
if T.latest_runs(3, ["other"]): bad.append("app filter")
try:
    T.Run(f"{TMP}/notrace"); bad.append("notrace accepted")
except ValueError:
    pass
print("ALLOK" if not bad else "\n".join(bad))
PY

echo "=== 3: breakdown"
out="$(cd "$TMP" && python3 "$TOOLS/breakdown.py" anchor unsampled roi named 2>&1 | noise)"
OUT="$out" pycheck "3a: sampled five-way split, unsampled split and copy overlap give the hand-computed fractions" <<'PY'
import json, os
bad = []
rows = {r["run_id"]: r for r in map(json.loads, os.environ["OUT"].splitlines())}
def close(label, got, want):
    for k in set(got) | set(want):
        if abs(got.get(k, 0) - want.get(k, 0)) > 1e-9: bad.append(f"{label} {k}: {got.get(k)} != {want.get(k)}")
a = rows["anchor"]
close("sampled", a["fractions"], {"kernel": .30, "copy": .15, "launch_sync": .10, "mpi": .20 + 25 / 300,
                                  "cpu": 25 / 300, "profiler": 25 / 300, "unattributed": 0})
if a["mode"] != "sampled" or abs(a["copy_total_frac"] - .20) > 1e-9 or abs(a["copy_under_kernels_share"] - .25) > 1e-9:
    bad.append(f"sampled extras {a['mode']} {a['copy_total_frac']} {a['copy_under_kernels_share']}")
u = rows["unsampled"]
close("unsampled", u["fractions"], {"kernel": .30, "copy": .15, "cuda_runtime_api": .10, "cuda_driver_api": .20,
                                    "outside_cuda": .25})
close("roi", rows["roi"]["fractions"], {"kernel": .50, "copy": 0, "cuda_runtime_api": 0, "cuda_driver_api": 0,
                                        "outside_cuda": .50})
close("named", rows["named"]["fractions"], {"kernel": .45, "copy": 0, "cuda_runtime_api": 0, "cuda_driver_api": 0,
                                            "outside_cuda": .55})
for r in rows.values():
    if abs(sum(r["fractions"].values()) - 1) > 1e-9: bad.append(f"{r['run_id']} sums to {sum(r['fractions'].values())}")
print("ALLOK" if not bad else "\n".join(bad))
PY
out="$(cd "$TMP" && python3 "$TOOLS/breakdown.py" anchor notrace 2>&1 | noise)"; rc=$?
if echo "$out" | /usr/bin/grep -q '"error": "ValueError: .*no prof/trace.sqlite'; then
    ok "3b: a run without a trace reports its error on its own line (the other runs still print)"
else
    bad "3b: $out"
fi

echo "=== 4: features and idle_api"
out="$(cd "$TMP" && python3 "$TOOLS/features.py" anchor roi 2>&1 | noise)"
OUT="$out" pycheck "4a: features: per-step and per-rank counts, median, busy fraction, copies, API classes" <<'PY'
import json, os
bad = []
rows = {r["run_id"]: r for r in map(json.loads, os.environ["OUT"].splitlines())}
a = rows["anchor"]
want = {"kernel_types": 1, "ranks": 1, "steps": 2, "kernel_median_us": 0.015, "busy_frac_per_gpu": 0.45,
        "kernel_time_frac": 0.30, "sync_time_frac": 0.10, "streams": 1, "window_source": "loop_anchor", "anchor_kernel": "loopk"}
for k, v in want.items():
    if (abs(a[k] - v) > 1e-9) if isinstance(v, float) else a[k] != v: bad.append(f"anchor {k}: {a[k]} != {v}")
if a["per_step_per_rank"]["launches"] != 1 or a["per_rank"]["sync_calls"] != 1 or a["per_rank"]["memcpy_calls"] != 1:
    bad.append(f"anchor counts {a['per_rank']} {a['per_step_per_rank']}")
if a["copies"] != {"h2d": {"count": 1, "bytes": 64, "s": 2e-8, "sizes": {"64": 1}}}: bad.append(f"copies {a['copies']}")
t = a["top_kernels"][0]
if (t["kernel"], t["blocks"], t["threads_per_block"], t["smem_B"]) != ("loopk", 4, 128, 1024): bad.append(f"top {t}")
r = rows["roi"]
if r["per_rank"]["launches"] != 2 or r["per_step_per_rank"] is not None or r["window_source"] != "roi_markers":
    bad.append(f"roi {r['per_rank']} {r['per_step_per_rank']} {r['window_source']}")
print("ALLOK" if not bad else "\n".join(bad))
PY
out="$(cd "$TMP" && python3 "$TOOLS/idle_api.py" anchor 2>&1 | noise)"
OUT="$out" pycheck "4b: idle_api lists the CUDA calls inside GPU idle time" <<'PY'
import json, os
r = json.loads(os.environ["OUT"])
got = {t["api"]: round(t["frac_of_window"], 9) for t in r["top"]}
print("ALLOK" if got == {"cuMemcpyAsync": 0.2, "cudaStreamSynchronize": 0.1} else got)
PY

echo "=== 5: counters and static"
# Level 1 run "cnt": ROI [0,100]; kernels by (mangled, grid, block): kA 4x128 three times, kA 8x128 once,
# kB 1x32 twice (10 ns each) -- kB is the shape ncu did not profile. Outside the ROI: one more kA 4x128.
# ncu (synthetic CSV exports): kA/4 inst 100, fadd 1, ffma 10, dfma 2; kA/8 inst 200; range inst 600
# (= 3*100 + 200 + 2*50) over two ROI entries. Expected: ROI inst 500, check -1/6, unprofiled launches
# 2/6, unprofiled time 20/(3*10 + 10 + 2*10), flop_fp32 3*(1 + 2*10) = 63, flop_fp64 3*(2*2) = 12.
pycheck "5a: counters.summarize weights each profiled shape by its ROI launches and reports what it did not profile" <<'PY'
import csv, json, os, sqlite3, sys
sys.path.insert(0, os.environ["TOOLS"]); TMP = os.environ["TMP"]
import counters as C
bad = []
P = 100 << 24
d = f"{TMP}/cnt"
os.makedirs(f"{d}/prof")
open(f"{d}/run_meta.txt", "w").write("level=1\napp=fake\ncase=c\nrun_id=cnt\nstatus=ok\nroi_excludes=-\n")
db = sqlite3.connect(f"{d}/prof/trace.sqlite")
db.execute("create table StringIds (id integer primary key, value text)")
db.executemany("insert into StringIds values (?, ?)", [(1, "_Z2kAv"), (2, "kA()"), (3, "_Z2kBv"), (4, "kB()")])
db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, globalPid int, mangledName int, "
           "demangledName int, gridX int, gridY int, gridZ int, blockX int, blockY int, blockZ int, "
           "registersPerThread int, staticSharedMemory int, dynamicSharedMemory int, streamId int)")
for s, e, m, g, b in [(5, 15, 1, 4, 128), (20, 30, 1, 4, 128), (40, 50, 1, 4, 128), (60, 70, 1, 8, 128),
                      (75, 85, 3, 1, 32), (86, 96, 3, 1, 32), (200, 210, 1, 4, 128)]:
    db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?,?,?,?,1,1,?,1,1,32,0,0,7)", (s, e, P, m, m + 1, g, b))
db.execute("create table NVTX_EVENTS (start int, end int, globalTid int, eventType int, text text, textId int)")
db.execute("insert into NVTX_EVENTS values (0, 100, ?, 59, 'hpcperf:roi', null)", (P + 1,))
db.commit()
out = f"{TMP}/cnt-ncu"
os.makedirs(out)
json.dump({"benchmark": "fake", "input_id": "c", "timing_run": None}, open(f"{out}/meta.json", "w"))
def export(path, metrics, rows):
    head = ["ID", "Kernel Name"] + list(metrics.values())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerow(["", ""] + ["unit"] * len(metrics))
        for name, vals in rows:
            w.writerow(["0", name] + [f"{vals.get(k, 0):,}" for k in metrics])
export(f"{out}/range.csv", C.HW, [("range", {"inst": 250, "l2_B": 1000}), ("range", {"inst": 350, "l2_B": 1000})])
export(f"{out}/kernels.csv", C.KERNEL, [
    ("_Z2kAv", {"inst": 100, "op_fadd": 1, "op_ffma": 10, "op_dfma": 2, "grid": 4, "block": 128, "l2_B": 50}),
    ("_Z2kAv", {"inst": 200, "grid": 8, "block": 128, "l2_B": 70})])
r = C.summarize(out, d)
t = r["roi_totals"]
def close(label, got, want):
    if got is None or abs(got - want) > 1e-9: bad.append(f"{label}: {got} != {want}")
close("range inst", r["range"]["inst"], 600)
close("roi inst", t["inst"], 500)
close("check", r["checks"]["inst"], 500 / 600 - 1)
close("unprofiled launches", r["checks"]["unprofiled_launch_frac"], 2 / 6)
close("unprofiled time", r["checks"]["unprofiled_time_frac"], 20e-9 / 60e-9)
close("flop_fp32", t["flop_fp32"], 63)
close("flop_fp64", t["flop_fp64"], 12)
close("launches", t["launches"], 6)
close("l2 ratio", r["checks"]["l2_B_cold_over_range"], (3 * 50 + 70) / 2000)
if r["range"]["roi_entries"] != 2: bad.append(f"entries {r['range']['roi_entries']}")
kb = [s for s in r["shapes"] if s["mangled"] == "_Z2kBv"]
if len(kb) != 1 or kb[0]["profiled"] != 0 or kb[0]["launches"] != 2 or kb[0]["per_launch"] is not None:
    bad.append(f"kB {kb}")
if not any("did not profile" in c for c in r["caveats"]): bad.append(f"caveats {r['caveats']}")
if json.load(open(f"{out}/counters.json"))["schema"] != "hpcperf-model-counters-1": bad.append("file")
if r["real"] is not None: bad.append("real block without a real pass")
# real pass: 4 of the 6 ROI launches profiled (kB missing): per-shape means weighted by the nsys launches
export(f"{out}/real.csv", C.REAL, [("_Z2kAv", {"dram_read_B": v, "grid": 4, "block": 128}) for v in (10, 20, 30)]
       + [("_Z2kAv", {"dram_read_B": 40, "grid": 8, "block": 128})])
r = C.summarize(out, d)
rl = r["real"]
close("real profiled", rl["profiled_launches"], 4)
close("real roi dram", rl["roi_kernels"]["dram_read_B"], 3 * 20 + 40)
close("real unprofiled", rl["roi_kernels"]["unprofiled_launches"], 2)
close("real profiled sum", rl["profiled_sum"]["dram_read_B"], 100)
if rl["sampled"] is not True: bad.append(f"sampled {rl['sampled']}")
ka = [s for s in r["shapes"] if s["mangled"] == "_Z2kAv" and s["grid"] == 4][0]["real"]
close("real first", ka["first"]["dram_read_B"], 10)
close("real mean", ka["mean"]["dram_read_B"], 20)
print("ALLOK" if not bad else "\n".join(bad))
PY
pycheck "5b: static.py: resource usage per kernel and SASS classes from cuobjdump output" <<'PY'
import os, sys
sys.path.insert(0, os.environ["TOOLS"])
import static as S
RES = """
Fatbin elf code:
================
arch = sm_100
Resource usage:
 Common:
  GLOBAL:0
 Function _Z2kAv:
  REG:31 STACK:8 SHARED:3072 LOCAL:16 CONSTANT[0]:912 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
SASS = """
Fatbin elf code:
================
arch = sm_100
		Function : _Z2kAv
        /*0000*/                   LDC R1, c[0x0][0x37c] ;                   /* 0x0 */
        /*0010*/                   FFMA R2, R3, R4, R5 ;                      /* 0x0 */
        /*0020*/              @!P0 DFMA R2, R4, R6, R8 ;                      /* 0x0 */
        /*0030*/                   IMAD.WIDE R4, R5, 0x4, R6 ;                /* 0x0 */
        /*0040*/                   LDG.E.128 R8, desc[UR4][R4.64] ;           /* 0x0 */
        /*0050*/                   REDG.E.ADD.STRONG.GPU desc[UR4][R4.64], R9 ; /* 0x0 */
        /*0060*/                   LDS R2, [R3] ;                             /* 0x0 */
        /*0070*/                   STL [R1], R2 ;                             /* 0x0 */
        /*0080*/                   FOOBAR R1 ;                                /* 0x0 */
        /*0090*/                   EXIT ;                                     /* 0x0 */
"""
S.run = lambda *a: RES if "--dump-resource-usage" in a else SASS
exe = os.path.join(os.environ["TMP"], "fake.exe"); open(exe, "wb").write(b"x")
d = S.describe(exe)
k = d["kernels"]["sm_100"]["_Z2kAv"]
want = {"regs": 31, "stack_B": 8, "smem_static_B": 3072, "local_B": 16, "const0_B": 912, "sass_inst": 10}
bad = [f"{x}: {k.get(x)} != {v}" for x, v in want.items() if k.get(x) != v]
cls = {"const": 1, "fp32": 1, "fp64": 1, "int": 1, "ld_global": 1, "atomic_global": 1, "shared": 1, "local": 1,
       "other": 1, "control": 1}
if k["sass_classes"] != cls: bad.append(f"classes {k['sass_classes']}")
print("ALLOK" if not bad else "\n".join(bad))
PY

# segments of "anchor" [900,1000]: the blocking cudaStreamSynchronize [900,910] ends segment 1; segment 2
# [910,1000] holds cuMemcpyAsync [945,965] (issue 20), 70 ns outside any call, device busy 35 + 10.
out="$(cd "$TMP" && python3 "$TOOLS/segments.py" anchor 2>&1 | noise)"
OUT="$out" pycheck "5c: segments: cut at blocking calls; issue, outside, blocking, busy and critical path per hand count" <<'PY'
import json, os
r = json.loads(os.environ["OUT"])
want = {"segments": 2, "launches": 0, "host_bound_segments": 1}
want_s = {"wall_s": 100, "issue_s": 20, "outside_s": 70, "blocking_s": 10, "device_busy_s": 45, "critical_s": 90}
bad = [f"{k}: {r[k]} != {v}" for k, v in want.items() if r[k] != v]
bad += [f"{k}: {r[k]} != {v}e-9" for k, v in want_s.items() if abs(r[k] - v * 1e-9) > 1e-15]
pats = {(p["launches"], p["ends_with"], p["count"]) for p in r["patterns"]}
if pats != {(0, "cudaStreamSynchronize", 1), (0, "end of window", 1)}: bad.append(f"patterns {pats}")
print("ALLOK" if not bad else "\n".join(bad))
PY

# workload_check with an injected registry module "fakebench": kernel k (3 launches, 30 blocks, 100 fp32
# fmas -> 200 FLOP, 640 sector bytes), compiled kernel c (FLOPs per unit checked across inputs), ROI 7 syncs
# and 4096 h2d bytes. Input a matches; input b has 1 extra fma in k, an unregistered kernel x, c's FLOPs per
# unit 10 % higher, and fp16 counts in k (HFMA2.MMA constant moves: INFO, not FAIL).
pycheck "5d: workload_check passes exact formulas, fails a wrong count, an unregistered kernel and a per-unit spread" <<'PY'
import os, sys, types
sys.path.insert(0, os.environ["TOOLS"])
import workloads, workload_check as C
m = types.ModuleType("workloads.fakebench")
m.KERNELS = {"k": {"launches": lambda p: 3, "blocks": lambda p: 30, "ops": {"fma32": lambda p: 100},
                   "global_B": lambda p: 640},
             "c": {"launches": lambda p: 1, "blocks": lambda p: p["n"], "units": lambda p: p["n"], "ops": "compiled"}}
m.ROI = {"sync_calls": lambda p: 7, "copy_h2d_B": lambda p: 4096}
sys.modules["workloads.fakebench"] = m
workloads.load = lambda b: m if b == "fakebench" else None
def rec(inp, n, fma, extra, cflop, fp16):
    shapes = [{"kernel": "k", "launches": 3, "grid": 10, "per_launch": {"flop_fp32": 2 * fma / 3, "flop_fp16": fp16,
               "l1_B": 640 / 3, "inst": 5, "smem_wavefronts": 1, "l2_B": 9}},
              {"kernel": "c", "launches": 1, "grid": n, "per_launch": {"flop_fp32": cflop * n, "flop_fp64": 0, "inst": n,
               "smem_wavefronts": 0, "l2_B": n}}]
    if extra:
        shapes.append({"kernel": "x", "launches": 1, "grid": 1, "per_launch": {"flop_fp32": 0}})
    nsys = [{"kernel": x["kernel"], "grid": x["grid"], "launches": x["launches"]} for x in shapes]
    return {"key": {"benchmark": "fakebench", "input_id": inp}, "problem": {"params": {"n": n}},
            "implementation": {"work": {"shapes": shapes},
                               "structure": {"sync_calls": 7, "copies": {"h2d": {"bytes": 4096, "count": 1}},
                                             "shapes": nsys}}}
report, ok = C.check([rec("a", 100, 100, False, 4.0, 0), rec("b", 200, 101, True, 4.4, 6)], 1e-3, 0.02)
st = {(r.get("input_id"), r["kernel"], r.get("per_block")): r for r in report}
bad = []
if ok: bad.append("overall ok despite failures")
if st[("a", "k", None)]["status"] != "PASS": bad.append(f"a/k {st[('a', 'k', None)]}")
if st[("b", "k", None)]["status"] != "FAIL" or st[("b", "k", None)]["checks"]["flop_fp32"]["status"] != "FAIL":
    bad.append(f"b/k {st[('b', 'k', None)]}")
if st[("b", "k", None)]["checks"]["flop_fp16"]["status"] != "INFO": bad.append("fp16 artifact not INFO")
if st[("b", "x", None)]["status"] != "FAIL": bad.append("unregistered kernel not FAIL")
if st[(None, "c", "flop_fp32")]["status"] != "FAIL": bad.append(f"compiled spread {st[(None, 'c', 'flop_fp32')]}")
if st[(None, "k", "inst")]["status"] != "PASS": bad.append("per-unit inst")
roi = [r for r in report if r["kernel"] == "(ROI)"]
if len(roi) != 4 or any(r["status"] != "PASS" for r in roi): bad.append(f"roi {roi}")
print("ALLOK" if not bad else "\n".join(bad))
PY

pycheck "5e: workload_check footprints (PASS, FAIL, noted INFO), ALLOCS count, HOST fit within and beyond the spread" <<'PY'
import os, sys, types
sys.path.insert(0, os.environ["TOOLS"])
import workloads, workload_check as C
m = types.ModuleType("workloads.fakefp")
m.ARRAYS = {"x": lambda p: 8 * p["n"], "y": lambda p: 8 * p["n"]}
m.ALLOCS = ["x", "y"]
m.HOST = {"elems": lambda p: p["n"]}
m.KERNELS = {"k": {"launches": lambda p: 2, "blocks": lambda p: 2, "reads": ["x", "y"], "writes": ["y"]},
             "g": {"launches": lambda p: 1, "blocks": lambda p: 1, "read_B": lambda p: 8 * p["n"]},
             "h": {"launches": lambda p: 1, "blocks": lambda p: 1, "reads": {"x": lambda p: 100},
                   "footprint_note": "data-dependent gather"}}
m.ROI = {"free_calls": lambda p: 0}
sys.modules["workloads.fakefp"] = m
workloads.load = lambda b: m if b == "fakefp" else None
def rec(inp, n, k_read, g_read, allocs, outside):
    pl = lambda r: {"dram_read_B": r, "dram_write_B": 0.0}
    shapes = [{"kernel": "k", "launches": 2, "grid": 1, "per_launch": pl(k_read / 2)},
              {"kernel": "g", "launches": 1, "grid": 1, "per_launch": pl(g_read)},
              {"kernel": "h", "launches": 1, "grid": 1, "per_launch": pl(5000.0)}]
    nsys = [{"kernel": x["kernel"], "grid": 1, "launches": x["launches"]} for x in shapes]
    return {"key": {"benchmark": "fakefp", "input_id": inp}, "problem": {"params": {"n": n}},
            "implementation": {"work": {"shapes": shapes},
                               "structure": {"alloc_calls": allocs, "free_calls": 0, "shapes": nsys,
                                             "segments": {"outside_s": outside}}}}
# a: footprints exact; b: k reads 10 % more (FAIL), allocs wrong (FAIL); host 1 us per element, b within 10 %
r1 = [rec("a", 1000, 2 * 16000, 8000, 2, 1e-3), rec("b", 2000, 2 * 32000 * 1.1, 16000, 3, 2.2e-3),
      rec("c", 4000, 2 * 64000, 32000, 2, 4e-3)]
report, ok = C.check(r1, 1e-3, 0.02)
st = {(r.get("input_id"), r["kernel"], r.get("per_block")): r for r in report}
bad = []
if ok: bad.append("overall ok despite failures")
fa = st[("a", "k", None)]["checks"]
if fa["footprint_reads"]["status"] != "PASS" or fa["footprint_writes"]["status"] != "INFO": bad.append(f"a/k {fa}")
if st[("b", "k", None)]["checks"]["footprint_reads"]["status"] != "FAIL": bad.append("b/k footprint not FAIL")
if st[("a", "g", None)]["checks"]["footprint_reads"]["status"] != "PASS": bad.append("read_B total not PASS")
if st[("a", "h", None)]["checks"]["footprint_reads"]["status"] != "INFO": bad.append("noted miss not INFO")
roi = {(r["input_id"], q): c["status"] for r in report if r["kernel"] == "(ROI)" and "checks" in r
       for q, c in r["checks"].items()}
if roi.get(("a", "alloc_calls")) != "PASS" or roi.get(("b", "alloc_calls")) != "FAIL": bad.append(f"allocs {roi}")
h = st[(None, "(HOST)", "outside_s")]
if h["status"] != "PASS" or abs(h["constants"]["elems"] - 1e-6) > 1e-7: bad.append(f"host fit {h}")
# host beyond the spread: one input 2x slower
r2 = [rec("a", 1000, 2 * 16000, 8000, 2, 1e-3), rec("b", 2000, 2 * 32000, 16000, 2, 4e-3),
      rec("c", 4000, 2 * 64000, 32000, 2, 4e-3)]
report2, ok2 = C.check(r2, 1e-3, 0.02)
h2 = [r for r in report2 if r["kernel"] == "(HOST)"][0]
if h2["status"] != "FAIL" or ok2: bad.append(f"host spread not FAIL {h2}")
print("ALLOK" if not bad else "\n".join(bad))
PY

echo
echo "tools/modeling tests: $pass passed, $failn failed"
[ "$failn" -eq 0 ]
