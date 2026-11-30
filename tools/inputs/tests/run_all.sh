#!/bin/bash
# Regression tests of the input registry (tools/inputs/hpcperf_inputs.py) and of the
# run.sh input selectors. No GPU execution: the tool is exercised on the committed
# inputs.yaml files and on log fixtures, the run.sh guards through HPCPERF_DRY_RUN=1
# (those cases are skipped when the app is not built in this worktree).
#   usage: tools/inputs/tests/run_all.sh          (source hpcperf_env.sh first: needs PyYAML)
set -u -o pipefail   # pipefail: a failing tool exit must not be masked by the noise filter
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="$(cd "$HERE/../../.." && pwd)"
TOOL="$R/tools/inputs/hpcperf_inputs.py"
FX="$HERE/fixtures"
pass=0; failn=0; skip=0
ok()  { echo "ok   $*"; pass=$((pass+1)); }
bad() { echo "FAIL $*"; failn=$((failn+1)); }
noise() { grep -viE 'lua|posix|no file|stack traceback|\[C\]|addto|no field' | grep -vE '^\s*$'; }
unset HPCPERF_GPUS HPCPERF_NP HPCPERF_SCALE_MODE HPCPERF_DRY_RUN HPCPERF_HIPBONE_INPUT HPCPERF_QUICKSILVER_INPUT_ID HPCPERF_LAMMPS_INPUT \
      HPCPERF_LAMMPS_STEPS HPCPERF_LAMMPS_STRONG HPCPERF_LAMMPS_LOCAL HPCPERF_QUICKSILVER_STEPS HPCPERF_QUICKSILVER_INPUT \
      HPCPERF_TEALEAF_INPUT HPCPERF_TEALEAF_DECK HPCPERF_SPARTA_INPUT HPCPERF_SPARTA_STRONG HPCPERF_SPARTA_LOCAL FAKE_MODE \
      HPCPERF_CLOVERLEAF_INPUT HPCPERF_CLOVERLEAF_DECK HPCPERF_LAGHOS_INPUT HPCPERF_LAGHOS_ARGS HPCPERF_LAGHOS_RS HPCPERF_LAGHOS_EPM HPCPERF_LAMMPS_VARIANT
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# ---- 1. every committed inputs.yaml validates; default_input is registered ----------------
for d in level1/background_subtraction level2/hipbone level2/quicksilver level3/lammps level2/tealeaf level3/sparta level2/cloverleaf level2/laghos; do
    out="$(python3 "$TOOL" validate "$R/$d" 2>&1 | noise)"; rc=$?
    [ $rc -eq 0 ] && grep -q ': OK' <<<"$out" && ok "validate $d" || bad "validate $d: $out"
    n="$(python3 "$TOOL" list "$R/$d" 2>/dev/null | wc -l)"
    [ "$n" -ge 2 ] && ok "$d registers $n inputs" || bad "$d: expected >= 2 inputs, got $n"
    python3 "$TOOL" list "$R/$d" 2>/dev/null | grep -q '(default)' && ok "$d: default input marked" || bad "$d: no default input"
done

# ---- 2. unknown ids and parameters are refused (exit 2), never guessed ---------------------
python3 "$TOOL" args "$R/level2/hipbone" no-such-input >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "unknown input id" "$TMP/e" && ok "unknown input id -> exit 2" || bad "unknown id: rc=$rc $(cat "$TMP/e")"
python3 "$TOOL" param "$R/level3/lammps" lj-32k no_such_key >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && ok "unknown parameter -> exit 2" || bad "unknown parameter: rc=$rc"
mkdir -p "$TMP/noregistry"; python3 "$TOOL" args "$TMP/noregistry" x >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -ne 0 ] && grep -q "no inputs.yaml" "$TMP/e" && ok "benchmark without inputs.yaml -> error" || bad "missing inputs.yaml not reported (rc=$rc)"

# ---- 3. schema errors are caught ----------------------------------------------------------
mkdir -p "$TMP/bad"
cat > "$TMP/bad/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: bad
level: 2
selector: HPCPERF_BAD_INPUT
default_input: nothere
entry: {kind: run.sh, path: level2/bad/run.sh}
timing: {scope: x, kind: total, unit: parsec, regex: 'time (\d+)', select: only}
baseline: {quantities: [{name: q, regex: 'q=(\d+)', compare: {rule: bogus}}]}
inputs:
  - {id: A_Bad, case: c, variant: nonsense, source: {kind: custom}, params: {}, backends_validated: []}
  - {id: dup, case: c, variant: size, source: {kind: upstream-file}, params: {}, backends_validated: []}
  - {id: dup, case: c, variant: size, source: {kind: derived}, params: {}, backends_validated: []}
EOF
out="$(python3 "$TOOL" validate "$TMP/bad" 2>&1 | noise)"; rc=$?
[ $rc -eq 1 ] && ok "invalid inputs.yaml -> exit 1" || bad "invalid inputs.yaml accepted (rc=$rc)"
for msg in "unit must be" "compare.rule must be" "id must match" "duplicate id" "variant must be" "must state 'derivation'" "must state 'upstream'" "default_input 'nothere'" "regex needs a named group"; do
    grep -q -- "$msg" <<<"$out" && ok "schema check: $msg" || bad "schema check missing: $msg"
done

# ---- 4. timing parsing: correct line, unit conversion, per-iteration work, failure modes ---
t="$(python3 "$TOOL" parse-timing "$R/level2/hipbone" "$FX/hipbone_nx24_p14.log" 2>&1 | noise)"
python3 - "$t" <<'PY' && ok "hipbone: elapsed field of the hipBone: line, seconds" || bad "hipbone parse: $t"
import json,sys; d=json.loads(sys.argv[1]); assert abs(d["main_compute_s"]-0.2876)<1e-9 and d["unit"]=="s" and d["kind"]=="total"
PY
t="$(python3 "$TOOL" parse-timing "$R/level2/quicksilver" "$FX/quicksilver_two_tables.log" 2>&1 | noise)"
python3 - "$t" <<'PY' && ok "quicksilver: 'main' from the Cumulative table (not Last Cycle), us -> s" || bad "quicksilver parse: $t"
import json,sys; d=json.loads(sys.argv[1]); assert abs(d["main_compute_s"]-7.057)<1e-6 and d["raw_value"]==7.057e6 and d["unit"]=="us"
PY
t="$(python3 "$TOOL" parse-timing "$FX/registry_bgsub_legacy" "$FX/bgsub_r102.log" --input w4096-h2048-merged0-r102 2>&1 | noise)"
python3 - "$t" <<'PY' && ok "background_subtraction: per-frame us x (repeat-2) frames" || bad "bgsub parse: $t"
import json,sys; d=json.loads(sys.argv[1]); assert d["work_count"]==100 and abs(d["main_compute_s"]-100*63.5e-6)<1e-9
PY
t="$(python3 "$TOOL" parse-timing "$R/level3/lammps" "$FX/lammps_lj.log" 2>&1 | noise)"
python3 - "$t" <<'PY' && ok "lammps: Loop time line" || bad "lammps parse: $t"
import json,sys; d=json.loads(sys.argv[1]); assert abs(d["main_compute_s"]-0.852877)<1e-9
PY
python3 "$TOOL" parse-timing "$R/level2/hipbone" "$FX/hipbone_nx24_p14.log" --rc 134 >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 1 ] && grep -q "failed run" "$TMP/e" && ok "nonzero exit code: timer not used" || bad "failed run parsed (rc=$rc)"
python3 "$TOOL" parse-timing "$R/level2/hipbone" "$FX/no_timer.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 1 ] && grep -q "no matching line" "$TMP/e" && ok "missing timer line -> error, no E2E substitute" || bad "missing timer accepted (rc=$rc)"
python3 "$TOOL" parse-timing "$R/level2/hipbone" "$FX/hipbone_two_lines.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 1 ] && grep -q "exactly one" "$TMP/e" && ok "ambiguous (two timer lines) -> error" || bad "ambiguous timer accepted (rc=$rc)"
python3 "$TOOL" parse-timing "$R/level2/hipbone" "$FX/hipbone_nan.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 1 ] && ok "non-finite timer value -> error" || bad "nan timer accepted (rc=$rc)"
python3 "$TOOL" parse-timing "$R/level2/hipbone" "$TMP/does-not-exist.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 1 ] && grep -q "missing" "$TMP/e" && ok "missing log -> error" || bad "missing log accepted (rc=$rc)"

# ---- 5. baseline extraction / comparison ---------------------------------------------------
mkbase() { # $1 bench_dir  $2 input_id  $3 quantities.json  -> stdout baseline json with workload
python3 - "$R" "$1" "$2" "$3" <<'PY'
import json, sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
doc = hi.load(sys.argv[2]); inp = hi.get_input(doc, sys.argv[3])
print(json.dumps({"benchmark": doc["benchmark"], "input_id": inp["id"], "workload": hi.workload_identity(doc, inp), "quantities": json.load(open(sys.argv[4]))}))
PY
}
python3 "$TOOL" extract "$R/level2/hipbone" "$FX/hipbone_nx24_p14.log" > "$TMP/hb.json" 2>/dev/null
python3 - "$TMP/hb.json" <<'PY' && ok "hipbone: residual norms and iteration count extracted" || bad "hipbone extract"
import json,sys; d=json.load(open(sys.argv[1])); assert d["cg_iterations"]["value"]==100 and d["r_norm_final"]["value"]<1e-8 and d["dofs"]["value"]==37595375
PY
mkbase "$R/level2/hipbone" coral2-nx24-p14 "$TMP/hb.json" > "$TMP/hb_baseline.json"
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$FX/hipbone_nx24_p14.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && grep -q '"ok": true' "$TMP/c.json" && grep -q '"verdict": "INCOMPLETE"' "$TMP/c.json" && ok "hipbone: log vs its own baseline -> nothing fails, but exit 3 INCOMPLETE (required r_norm_final still record)" || bad "hipbone self-compare rc=$rc"
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$FX/hipbone_bad_residual.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && grep -q '"r_norm_initial"' "$TMP/c.json" && ok "hipbone: initial residual off by 5% -> compare fails (1% rule)" || bad "bad initial residual accepted (rc=$rc)"
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$FX/hipbone_99_iterations.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && grep -q '"cg_iterations"' "$TMP/c.json" && ok "hipbone: 99 instead of 100 CG iterations -> compare fails (exact)" || bad "iteration count mismatch accepted (rc=$rc)"
python3 - "$TMP/hb.json" <<'PY2' && ok "hipbone: final residual is recorded (rule record, tolerance TBD)" || bad "hipbone final residual not recorded"
import json,sys; d=json.load(open(sys.argv[1])); assert d["r_norm_final"]["value"] > 0
PY2
python3 "$TOOL" extract "$R/level3/lammps" "$FX/lammps_rhodo.log" --input rhodo-32k > "$TMP/rh.json" 2>/dev/null
python3 - "$TMP/rh.json" <<'PY' && ok "lammps rhodo: per-input override reads thermo_style multi blocks (first=step 0, last=step 100)" || bad "rhodo extract: $(cat "$TMP/rh.json")"
import json,sys; d=json.load(open(sys.argv[1]))
assert abs(d["toteng_step0"]["value"]-(-25356.2057))<1e-6 and abs(d["toteng_step100"]["value"]-(-25290.7364))<1e-6 and abs(d["press_step100"]["value"]-6.7352)<1e-6
PY
python3 "$TOOL" extract "$R/level2/quicksilver" "$FX/quicksilver_two_tables.log" > "$TMP/qs.json" 2>/dev/null
python3 - "$TMP/qs.json" <<'PY' && ok "quicksilver: four PASS lines present, no FAIL, last-cycle tallies recorded" || bad "quicksilver extract: $(cat "$TMP/qs.json")"
import json,sys; d=json.load(open(sys.argv[1]))
assert all(d[k]["present"] for k in ("pass_ratios","pass_facet","pass_no_loss","pass_fluence")) and not d["fail_marker"]["present"]
assert d["final_cycle_census"]["value"]==91801 and d["final_cycle_num_seg"]["value"]==1868057 and abs(d["final_cycle_scalar_flux"]["value"]-5.918521e5)<1
PY
python3 "$TOOL" extract "$FX/registry_bgsub_legacy" "$FX/bgsub_r102.log" > "$TMP/bg.json" 2>/dev/null
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['max_error']['value']==0 and d['pass_marker']['present']" "$TMP/bg.json" && mkbase "$FX/registry_bgsub_legacy" w4096-h2048-merged0-r102 "$TMP/bg.json" > "$TMP/bg_base.json"
[ $? -eq 0 ] && ok "background_subtraction: Max error 0 + PASS extracted" || bad "bgsub extract"
python3 "$TOOL" compare "$FX/registry_bgsub_legacy" "$TMP/bg_base.json" "$FX/bgsub_fail.log" >/dev/null 2>&1; rc=$?
[ $rc -eq 1 ] && ok "background_subtraction: 'Max error is 3' + FAIL -> compare fails" || bad "bgsub FAIL log accepted (rc=$rc)"

# ---- 6. run.sh selectors (dry-run; needs the built app) -------------------------------------
export HPCPERF_DRY_RUN=1
if [ -x "$R/build/level2/hipbone/cuda/hipBone" ]; then
    out="$(HPCPERF_HIPBONE_INPUT=bogus "$R/level2/hipbone/run.sh" CUDA 2>&1 | noise)"; rc=${PIPESTATUS[0]}
    grep -q "unknown input id" <<<"$out" && ok "hipbone run.sh: unknown id refused" || bad "hipbone unknown id: $out"
    out="$(HPCPERF_HIPBONE_INPUT=sweep-nx16-p8 "$R/level2/hipbone/run.sh" CUDA -nx 8 2>&1 | noise)"
    grep -q "mutually exclusive" <<<"$out" && ok "hipbone run.sh: id + extra args refused" || bad "hipbone id+args: $out"
    out="$(HPCPERF_HIPBONE_INPUT=sweep-nx16-p8 "$R/level2/hipbone/run.sh" CUDA 2>&1 | noise)"
    grep -q -- '-nx 16 -ny 16 -nz 16 -p 8 -v' <<<"$out" && ok "hipbone run.sh: id resolves to its registered args" || bad "hipbone id args: $out"
    out="$("$R/level2/hipbone/run.sh" CUDA 2>&1 | noise)"
    grep -q -- '-nx 24 -ny 24 -nz 24 -p 14' <<<"$out" && ! grep -q 'input=' <<<"$out" && ok "hipbone run.sh: default command unchanged" || bad "hipbone default changed: $out"
else skip=$((skip+1)); echo "skip hipbone run.sh (not built)"; fi
if [ -x "$R/build/level2/quicksilver/cuda/qs" ]; then
    out="$(HPCPERF_GPUS=2 HPCPERF_QUICKSILVER_INPUT_ID=coral2-p1-1rank "$R/level2/quicksilver/run.sh" CUDA 2>&1 | noise)"
    grep -q "single-rank deck" <<<"$out" && ok "quicksilver run.sh: verbatim deck at 2 ranks refused" || bad "quicksilver 2-rank verbatim: $out"
    out="$(HPCPERF_QUICKSILVER_STEPS=5 HPCPERF_QUICKSILVER_INPUT_ID=coral2-p1-1rank "$R/level2/quicksilver/run.sh" CUDA 2>&1 | noise)"
    grep -q "mutually exclusive" <<<"$out" && ok "quicksilver run.sh: id + size knob refused" || bad "quicksilver id+knob: $out"
    out="$(HPCPERF_QUICKSILVER_INPUT_ID=coral2-p2-1rank "$R/level2/quicksilver/run.sh" CUDA 2>&1 | noise)"
    grep -q 'Coral2_P2_1.inp$' <<<"$(grep 'command:' <<<"$out")" && ok "quicksilver run.sh: verbatim deck passed with -i only" || bad "quicksilver verbatim cmd: $out"
    out="$("$R/level2/quicksilver/run.sh" CUDA 2>&1 | noise)"
    grep -q 'mesh=8x8x8 particles=100000 steps=20$' <<<"$out" && ok "quicksilver run.sh: default command unchanged" || bad "quicksilver default changed: $out"
else skip=$((skip+1)); echo "skip quicksilver run.sh (not built)"; fi
if [ -x "$R/build/level3/lammps/cuda/lmp_kokkos_cuda" ] && [ -f "$R/level3/lammps/src/bench/in.lj" ]; then
    out="$(HPCPERF_SCALE_MODE=strong HPCPERF_LAMMPS_INPUT=lj-2m "$R/level3/lammps/run.sh" CUDA 2>&1 | noise)"
    grep -q "mutually exclusive" <<<"$out" && ok "lammps run.sh: id + strong mode refused" || bad "lammps id+strong: $out"
    out="$(HPCPERF_LAMMPS_STEPS=10 HPCPERF_LAMMPS_INPUT=lj-2m "$R/level3/lammps/run.sh" CUDA 2>&1 | noise)"
    grep -q "mutually exclusive" <<<"$out" && ok "lammps run.sh: id + steps knob refused" || bad "lammps id+steps: $out"
    out="$(HPCPERF_LAMMPS_INPUT=eam-32k "$R/level3/lammps/run.sh" CUDA 2>&1 | noise)"
    deck="$R/build/level3/lammps/cuda/run/.dryrun/in.eam.input.eam-32k"
    grep -q "in.eam" <<<"$out" && grep -q "^pair_coeff .* $R/level3/lammps/src/bench/Cu_u3.eam" "$deck" && ok "lammps run.sh: eam deck derived with absolute potential path (frozen src untouched)" || bad "lammps eam deck: $(grep pair_coeff "$deck" 2>&1)"
    cmp -s "$R/level3/lammps/src/bench/in.eam" <(sed -e 's/^run             ${steps}/run             100/' -e "s#$R/level3/lammps/src/bench/##" "$deck") && ok "lammps: derived eam deck differs from upstream only in run/path substitution" || bad "lammps: derived eam deck drifted from upstream"
    out="$("$R/level3/lammps/run.sh" CUDA 2>&1 | noise)"
    grep -q 'mode=smoke ranks=1 box=20x20x20' <<<"$out" && ! grep -q 'input=' <<<"$out" && ok "lammps run.sh: default smoke command unchanged" || bad "lammps default changed: $out"
else skip=$((skip+1)); echo "skip lammps run.sh (not built/materialized)"; fi
if [ -x "$R/build/level2/tealeaf/cuda/cuda-tealeaf" ]; then
    out="$(HPCPERF_TEALEAF_DECK=tea.in HPCPERF_TEALEAF_INPUT=bm4-1000sq-10steps "$R/level2/tealeaf/run.sh" CUDA 2>&1 | noise)"
    grep -q "mutually exclusive" <<<"$out" && ok "tealeaf run.sh: id + HPCPERF_TEALEAF_DECK refused" || bad "tealeaf id+deck: $out"
    out="$(HPCPERF_TEALEAF_INPUT=bm4-1000sq-10steps "$R/level2/tealeaf/run.sh" CUDA --solver cg 2>&1 | noise)"
    grep -q "mutually exclusive" <<<"$out" && ok "tealeaf run.sh: id + extra args refused" || bad "tealeaf id+args: $out"
    out="$(HPCPERF_TEALEAF_INPUT=bm6-8000sq-10steps "$R/level2/tealeaf/run.sh" CUDA 2>&1 | noise)"
    grep -q -- '--file .*/Benchmarks/tea_bm_6.in' <<<"$out" && grep -q -- '--out .*/tea.input.bm6-8000sq-10steps.out' <<<"$out" && ok "tealeaf run.sh: id resolves to its deck and a per-input log" || bad "tealeaf id deck: $out"
    out="$("$R/level2/tealeaf/run.sh" CUDA 2>&1 | noise)"
    grep -q -- '--file .*/Benchmarks/tea_bm_5.in' <<<"$out" && grep -q -- '--out .*/run/tea.out' <<<"$out" && ! grep -q 'input=' <<<"$out" && ok "tealeaf run.sh: default command unchanged" || bad "tealeaf default changed: $out"
else skip=$((skip+1)); echo "skip tealeaf run.sh (not built)"; fi
if [ -n "$(find "$R/build/level3/sparta/cuda" -maxdepth 2 -name spa_kokkos_cuda -type f 2>/dev/null)" ] && [ -f "$R/level3/sparta/src/bench/in.sphere" ]; then
    out="$(HPCPERF_SCALE_MODE=strong HPCPERF_SPARTA_INPUT=collide-1m "$R/level3/sparta/run.sh" CUDA 2>&1 | noise)"
    grep -q "mutually exclusive" <<<"$out" && ok "sparta run.sh: id + strong mode refused" || bad "sparta id+strong: $out"
    out="$(HPCPERF_SPARTA_LOCAL=20 HPCPERF_SPARTA_INPUT=collide-1m "$R/level3/sparta/run.sh" CUDA 2>&1 | noise)"
    grep -q "mutually exclusive" <<<"$out" && ok "sparta run.sh: id + size knob refused" || bad "sparta id+knob: $out"
    out="$(HPCPERF_SPARTA_INPUT=sphere-1m "$R/level3/sparta/run.sh" CUDA 2>&1 | noise)"
    grep -q -- '-in in.sphere -var x 40 -var y 50 -var z 50' <<<"$out" && grep -q 'log.input.sphere-1m.np1.sparta' <<<"$out" && ok "sparta run.sh: id resolves to deck + size + per-input log" || bad "sparta sphere: $out"
    out="$("$R/level3/sparta/run.sh" CUDA 2>&1 | noise)"
    grep -q -- '-in in.collide -var x 10 -var y 10 -var z 10' <<<"$out" && grep -q 'log.smoke.np1.sparta' <<<"$out" && ! grep -q 'input=' <<<"$out" && ok "sparta run.sh: default smoke command unchanged" || bad "sparta default changed: $out"
else skip=$((skip+1)); echo "skip sparta run.sh (not built/materialized)"; fi
unset HPCPERF_DRY_RUN

# ---- 7. frozen Level 3 source tree untouched by the input machinery -----------------------
if [ -f "$R/level3/lammps/provenance/source.lock.yaml" ] && [ -d "$R/level3/lammps/src" ]; then
    st="$("$R/tools/prepare_benchmark.sh" level3 lammps --status 2>&1 | noise | grep -o 'PREPARE STATUS lammps [A-Z_]*')"
    [ "$st" = "PREPARE STATUS lammps READY" ] && ok "lammps frozen tree still READY (source_tree_sha256 unchanged)" || bad "lammps frozen tree: $st"
else skip=$((skip+1)); echo "skip frozen-tree check (lammps not materialized)"; fi
if [ -f "$R/level3/sparta/provenance/source.lock.yaml" ] && [ -d "$R/level3/sparta/src" ]; then
    st="$("$R/tools/prepare_benchmark.sh" level3 sparta --status 2>&1 | noise | grep -o 'PREPARE STATUS sparta [A-Z_]*')"
    [ "$st" = "PREPARE STATUS sparta READY" ] && ok "sparta frozen tree still READY (source_tree_sha256 unchanged)" || bad "sparta frozen tree: $st"
else skip=$((skip+1)); echo "skip frozen-tree check (sparta not materialized)"; fi

# ---- 8. negative cases: the tool must never report an unverified result as verified ---------
# 8a. a science field missing from the log -> the comparison fails on that quantity
grep -v '^CG: initial res norm' "$FX/hipbone_nx24_p14.log" > "$TMP/hb_nofield.log"
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$TMP/hb_nofield.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x for x in d['checks']}; assert not d['ok'] and not d['verified'] and not c['r_norm_initial']['ok'] and 'no matching line' in c['r_norm_initial']['error']" "$TMP/c.json" 2>/dev/null \
    && ok "neg: missing science field (r_norm_initial) -> compare fails, verified=false" || bad "neg: missing field accepted (rc=$rc) $(cat "$TMP/c.json")"
# 8b. NaN / Inf in science fields -> not finite -> fails (also for a record-only quantity)
sed -e 's/^CG: initial res norm .*/CG: initial res norm inf /' -e 's/^CG: it 100, r norm [^,]*,/CG: it 100, r norm nan,/' "$FX/hipbone_nx24_p14.log" > "$TMP/hb_naninf.log"
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$TMP/hb_naninf.log" >"$TMP/c.json" 2>/dev/null; rc=$?
# hipBone's value regexes use [0-9.eE+-]+, so a printed nan/inf does not match at all and surfaces as
# "no matching line"; a regex that does capture the token (\S+, fake benchmark below) yields "not finite".
# Both are failures of that quantity; neither ever becomes a float nan that compares equal to itself.
[ $rc -eq 1 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x for x in d['checks']}; assert not d['ok'] and not c['r_norm_initial']['ok'] and ('not finite' in c['r_norm_initial']['error'] or 'no matching line' in c['r_norm_initial']['error']) and not c['r_norm_final']['ok'] and ('not finite' in c['r_norm_final']['error'] or 'no matching line' in c['r_norm_final']['error'])" "$TMP/c.json" 2>/dev/null \
    && ok "neg: inf initial residual + nan final residual -> both quantities fail (the record rule too)" || bad "neg: nan/inf accepted (rc=$rc) $(cat "$TMP/c.json")"
python3 "$TOOL" extract "$R/level2/hipbone" "$TMP/hb_naninf.log" 2>/dev/null | grep -q '"value": null' && ok "neg: extract reports nan/inf as no value (never a float nan)" || bad "neg: extract emitted a non-finite value"
# 8c. a modified final result (LAMMPS TotEng at step 100 shifted by 1e-3) -> the 1e-5 rule fails
python3 "$TOOL" extract "$R/level3/lammps" "$FX/lammps_lj.log" --input lj-32k > "$TMP/lj.json" 2>/dev/null
mkbase "$R/level3/lammps" lj-32k "$TMP/lj.json" > "$TMP/lj_baseline.json"
python3 - "$FX/lammps_lj.log" "$TMP/lj_mod.log" <<'PY'
import re,sys
out=[]
for ln in open(sys.argv[1]):
    if re.match(r'^\s+100\s+', ln):
        f=ln.split(); f[4]="%.7f" % (float(f[4])+1e-3); ln="  ".join(f)+"\n"    # TotEng column of thermo_style one
    out.append(ln)
open(sys.argv[2],"w").write("".join(out))
PY
python3 "$TOOL" compare "$R/level3/lammps" "$TMP/lj_baseline.json" "$FX/lammps_lj.log" --input lj-32k >/dev/null 2>&1 && ok "neg-control: unmodified lj log compares equal (rc 0, verified)" || bad "neg-control: unmodified lj log failed"
python3 "$TOOL" compare "$R/level3/lammps" "$TMP/lj_baseline.json" "$TMP/lj_mod.log" --input lj-32k >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x for x in d['checks']}; assert not c['toteng_step100']['ok'] and c['toteng_step100']['rel_err']>1e-5 and c['temp_step100']['ok']" "$TMP/c.json" 2>/dev/null \
    && ok "neg: TotEng@100 shifted by 1e-3 -> toteng_step100 fails the 1e-5 rule, other fields still pass" || bad "neg: modified result accepted (rc=$rc) $(cat "$TMP/c.json")"
# 8d. a baseline that belongs to another input / another benchmark is refused (exit 2)
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$FX/hipbone_nx24_p14.log" --input sweep-nx16-p8 >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "belongs to input 'coral2-nx24-p14'" "$TMP/e" && ok "neg: baseline of another input -> exit 2, refused" || bad "neg: cross-input baseline accepted (rc=$rc) $(cat "$TMP/e")"
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/lj_baseline.json" "$FX/hipbone_nx24_p14.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "belongs to benchmark 'lammps'" "$TMP/e" && ok "neg: baseline of another benchmark -> exit 2, refused" || bad "neg: cross-benchmark baseline accepted (rc=$rc)"
# 8e. nonzero exit code: neither the timer nor the comparison uses the output
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$FX/hipbone_nx24_p14.log" --rc 134 >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && grep -q '"verified": false' "$TMP/c.json" && grep -q 'exited 134' "$TMP/c.json" && ok "neg: candidate exited 134 -> compare fails without reading the science fields" || bad "neg: failed candidate compared (rc=$rc)"
# 8f. exit 0 but the log says FAIL (background_subtraction really does this: printf FAIL; return 0)
python3 "$TOOL" compare "$FX/registry_bgsub_legacy" "$TMP/bg_base.json" "$FX/bgsub_fail.log" --rc 0 >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x for x in d['checks']}; assert not c['fail_marker']['ok'] and not c['pass_marker']['ok'] and not c['max_error']['ok']" "$TMP/c.json" 2>/dev/null \
    && ok "neg: exit 0 + 'FAIL' + 'Max error is 3' -> all three markers fail" || bad "neg: FAIL log with exit 0 accepted (rc=$rc)"
# 8h. record-only rules: nothing fails, but nothing is verified either -> exit 3, never 0
mkdir -p "$TMP/reconly"
cat > "$TMP/reconly/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: hipbone
level: 2
selector: HPCPERF_HIPBONE_INPUT
default_input: coral2-nx24-p14
entry: {kind: run.sh, path: level2/hipbone/run.sh, backend_arg: CUDA}
timing: {scope: x, kind: total, unit: s, regex: '^hipBone: \d+, \d+, (?P<value>[0-9.eE+-]+), \d+,', select: only}
baseline:
  quantities:
    - {name: r_norm_final, regex: '^CG: it 100, r norm (?P<value>[0-9.eE+-]+)', select: only, compare: {rule: record}}
    - {name: r_norm_initial, regex: '^CG: initial res norm (?P<value>[0-9.eE+-]+)', select: only, compare: {rule: record}}
inputs:
  - {id: coral2-nx24-p14, case: c, variant: default, source: {kind: upstream-parameterized, upstream: x}, params: {}, args: [], backends_validated: [cuda]}
EOF
mkbase "$TMP/reconly" coral2-nx24-p14 "$TMP/hb.json" > "$TMP/reconly_baseline.json"     # identity of the record-only registry's own input
python3 "$TOOL" compare "$TMP/reconly" "$TMP/reconly_baseline.json" "$FX/hipbone_99_iterations.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && grep -q '"record_only": true' "$TMP/c.json" && grep -q '"verified": false' "$TMP/c.json" && ok "neg: all rules record-only -> exit 3 (inconclusive), verified=false, ok=true" || bad "neg: record-only compare returned rc=$rc $(cat "$TMP/c.json")"
# 8i. baseline and candidate are the same output file -> refused (exit 2)
mkbase "$R/level2/hipbone" coral2-nx24-p14 "$TMP/hb.json" | python3 -c "import json,sys; b=json.load(sys.stdin); b['log']=sys.argv[1]; print(json.dumps(b))" "$FX/hipbone_nx24_p14.log" > "$TMP/hb_same.json"
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_same.json" "$FX/hipbone_nx24_p14.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "same output file" "$TMP/e" && ok "neg: baseline and candidate read the same file -> exit 2, refused" || bad "neg: same-file compare accepted (rc=$rc)"
cp "$FX/hipbone_nx24_p14.log" "$TMP/hb_copy.log"
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_same.json" "$TMP/hb_copy.log" >/dev/null 2>&1; rc=$?
[ $rc -eq 3 ] && ok "neg-control: a different file with the same content is compared normally (exit 3 = hipBone's INCOMPLETE, not a refusal)" || bad "neg-control: copy refused (rc=$rc)"

# ---- 8j. compile-time inputs: an unmaterialized configuration is registered but never run (nothing substituted)
mkdir -p "$TMP/ct"
cat > "$TMP/ct/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: ct
level: 1
selector: null
default_input: class-b
entry: {kind: binary, path: build/fake/fake_bin}
timing: {scope: x, kind: total, unit: s, regex: '^time (?P<value>[0-9.]+) s$', select: only}
baseline: {quantities: [{name: pass_marker, regex: '^PASS$', compare: {rule: present}}]}
coverage: {status: BLOCKED, reason: other classes need regenerated build parameters, blocker: class headers not generated}
inputs:
  - {id: class-b, case: c, variant: build-config, input_form: compile-time, build_config: {CLASS: B}, source: {kind: upstream-parameterized, upstream: x}, params: {}, args: [], backends_validated: [cuda]}
  - {id: class-c, case: c, variant: build-config, input_form: compile-time, materialized: false, build_config: {CLASS: C}, source: {kind: upstream-parameterized, upstream: x}, params: {}, args: [], backends_validated: []}
EOF
python3 "$TOOL" validate "$TMP/ct" >/dev/null 2>&1 && ok "compile-time: registry with coverage BLOCKED and an unmaterialized class validates" || bad "compile-time registry invalid: $(python3 "$TOOL" validate "$TMP/ct" 2>&1 | noise)"
mkdir -p "$TMP/cov1" "$TMP/cov2" "$TMP/cov3"
sed -e 's/status: BLOCKED, reason: other classes need regenerated build parameters, blocker: class headers not generated/status: MULTI_INPUT/' "$TMP/ct/inputs.yaml" > "$TMP/cov1/inputs.yaml"
out="$(python3 "$TOOL" validate "$TMP/cov1" 2>&1 | noise || true)"; echo "$out" | grep -q 'MULTI_INPUT needs at least two runnable' && ok "coverage: MULTI_INPUT with one runnable input (the other unmaterialized) is refused" || bad "coverage MULTI_INPUT with one runnable input accepted"
sed -e 's/status: BLOCKED, reason: other classes need regenerated build parameters, blocker: class headers not generated/status: SINGLE_INPUT, reason: only class B is materialized/' "$TMP/ct/inputs.yaml" > "$TMP/cov2/inputs.yaml"
python3 "$TOOL" validate "$TMP/cov2" >/dev/null 2>&1 && ok "coverage: SINGLE_INPUT = exactly one runnable input validates" || bad "coverage SINGLE_INPUT with one runnable input refused: $(python3 "$TOOL" validate "$TMP/cov2" 2>&1 | noise)"
sed -e 's/materialized: false, //' "$TMP/ct/inputs.yaml" > "$TMP/cov3/inputs.yaml"
out="$(python3 "$TOOL" validate "$TMP/cov3" 2>&1 | noise || true)"; echo "$out" | grep -q 'BLOCKED means at most one runnable' && ok "coverage: BLOCKED with two runnable inputs is refused (it is MULTI_INPUT)" || bad "coverage BLOCKED with two runnable inputs accepted"
sed -e 's/materialized: false, //' -e 's/input_form: compile-time, build_config: {CLASS: C}/build_config: {CLASS: C}/' "$TMP/ct/inputs.yaml" > "$TMP/ct/bad.yaml"; mkdir -p "$TMP/ct2"; cp "$TMP/ct/bad.yaml" "$TMP/ct2/inputs.yaml"
python3 "$TOOL" validate "$TMP/ct2" 2>&1 | noise | grep -q 'compile-time input needs build_config\|materialized' ; [ $? -eq 0 ] || true
python3 "$TOOL" args "$TMP/ct" class-c >/dev/null 2>&1; rc=$?
[ $rc -eq 0 ] && ok "compile-time: args/show of an unmaterialized input still work (read/display)" || bad "compile-time args rc=$rc"
python3 - "$R" "$TMP/ct" <<'PY' && ok "compile-time: build_command refuses an unmaterialized input (never runs the class-B binary for it)" || bad "compile-time build_command did not refuse"
import sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
from pathlib import Path
doc = hi.load(sys.argv[2]); inp = hi.get_input(doc, "class-c")
try:
    hi.build_command(doc, inp, Path(sys.argv[1]), Path(sys.argv[2]), 1); sys.exit(1)
except hi.InputError as ex:
    assert "not materialized" in str(ex); sys.exit(0)
PY
python3 - "$R" "$TMP/ct" <<'PY' && ok "compile-time: build_config is part of the workload identity (class-b != class-c)" || bad "compile-time workload identity"
import sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
doc = hi.load(sys.argv[2]); a = hi.workload_identity(doc, hi.get_input(doc, "class-b")); b = hi.workload_identity(doc, hi.get_input(doc, "class-c"))
assert a["params"]["_build_config"] == {"CLASS": "B"} and hi.workload_mismatch(a, b)
PY
# ---- 8n. per-input timing override (a sweep-like input times its own summary line; another input has no timer)
mkdir -p "$TMP/tov/build/fake" "$TMP/tov/level1/tov"; touch "$TMP/tov/hpcperf_env.sh"
printf '#!/bin/sh\ncase "$1" in sweep) echo "block time 1.0 s"; echo "block time 2.0 s"; echo "best: sum 3.0 s";; short) echo "no timer here";; *) echo "time 4.0 s";; esac\necho PASS\n' > "$TMP/tov/build/fake/tov_bin"; chmod +x "$TMP/tov/build/fake/tov_bin"
cat > "$TMP/tov/level1/tov/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: tov
level: 1
selector: null
default_input: plain
entry: {kind: binary, path: build/fake/tov_bin}
timing: {scope: the benchmark's time line, kind: total, unit: s, regex: '^time (?P<value>[0-9.]+) s$', select: only}
baseline: {quantities: [{name: pass_marker, regex: '^PASS$', compare: {rule: present}}]}
coverage: {status: MULTI_INPUT}
inputs:
  - {id: plain, case: c, variant: default, source: {kind: upstream-file, upstream: x}, params: {}, args: [plain], backends_validated: [cuda]}
  - {id: sweep, case: c, variant: parameter, source: {kind: upstream-file, upstream: x}, params: {}, args: [sweep], backends_validated: [cuda],
     timing: {scope: the best block of the sweep, kind: total, unit: s, regex: '^best: sum (?P<value>[0-9.]+) s$', select: only}}
  - {id: short, case: c, variant: case, source: {kind: upstream-file, upstream: x}, params: {}, args: [short], backends_validated: [cuda],
     timing: {kind: none, status: NEEDS_TIMING_SUPPORT, reason: this deck is shorter than the timed window}}
EOF
python3 "$TOOL" validate "$TMP/tov/level1/tov" >/dev/null 2>&1 && ok "per-input timing: registry with two overrides validates" || bad "per-input timing registry invalid: $(python3 "$TOOL" validate "$TMP/tov/level1/tov" 2>&1 | noise)"
sed -e "s/regex: '^best: sum (?P<value>\[0-9.\]+) s\$'/regex: '^best: sum [0-9.]+ s$'/" "$TMP/tov/level1/tov/inputs.yaml" > "$TMP/tov/bad.yaml"; mkdir -p "$TMP/tov2/level1/tov"; cp "$TMP/tov/bad.yaml" "$TMP/tov2/level1/tov/inputs.yaml"
out="$(python3 "$TOOL" validate "$TMP/tov2/level1/tov" 2>&1 | noise || true)"; echo "$out" | grep -q "input 'sweep'.timing.regex needs a named group" && ok "per-input timing: the override is validated like the benchmark timer (regex without value group refused)" || bad "per-input timing override not validated: $out"
python3 "$TOOL" measure "$TMP/tov/level1/tov" sweep --out "$TMP/tov_sweep" --warmup 1 --reps 2 --timeout 30 >/dev/null 2>&1; rc=$?
python3 - "$TMP/tov_sweep/measurement.json" <<'PY' && ok "per-input timing: the sweep input is timed from its own summary line (3.0 s, timing_override recorded), exit 0" || bad "per-input timing sweep measurement (rc=$rc)"
import json, sys; d = json.load(open(sys.argv[1]))
assert d["timing_override"] is True and abs(d["summary"]["main_compute_s"]["median"] - 3.0) < 1e-9 and d["summary"]["timing_status"] == "NATIVE", d["summary"]
PY
python3 "$TOOL" measure "$TMP/tov/level1/tov" short --out "$TMP/tov_short" --warmup 1 --reps 2 --timeout 30 >/dev/null 2>&1; rc=$?
python3 - "$TMP/tov_short/measurement.json" <<'PY' && [ $rc -eq 0 ] && ok "per-input timing: kind none on one input -> NEEDS_TIMING_SUPPORT for that input only, runs recorded, exit 0" || bad "per-input timing none (rc=$rc)"
import json, sys; d = json.load(open(sys.argv[1]))
assert d["summary"]["timing_status"] == "NEEDS_TIMING_SUPPORT" and d["summary"]["run_completed"] is True and d["summary"]["main_compute_s"] is None, d["summary"]
PY
python3 "$TOOL" measure "$TMP/tov/level1/tov" plain --out "$TMP/tov_plain" --warmup 1 --reps 2 --timeout 30 >/dev/null 2>&1
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['timing_override'] is False and abs(d['summary']['main_compute_s']['median']-4.0)<1e-9" "$TMP/tov_plain/measurement.json" && ok "per-input timing: inputs without an override keep the benchmark timer" || bad "benchmark timer changed by the override feature"
# ---- 8p. the selector helper sourced a second time (run.sh -> hpcperf_launch_common.sh) keeps the input's arguments
out="$(bash -c 'source "$1/tools/inputs/hpcperf_input_selector.sh"; HPCPERF_REMHOS_INPUT=cube-remap-rs1; hpcperf_apply_input "$1/level2/remhos" HPCPERF_REMHOS_INPUT || exit 9; source "$1/tools/inputs/hpcperf_input_selector.sh"; printf "%s " "${HPCPERF_INPUT_ARGS[@]}"' _ "$R" 2>/dev/null)"
[ "$out" = "-rs 1 -dt 0.02 " ] && ok "selector helper: re-sourcing after hpcperf_apply_input keeps HPCPERF_INPUT_ARGS (remhos cube-remap-rs1: '$out')" || bad "selector helper re-source dropped the arguments: '$out'"
# ---- 8o. identity: the registry-side identity tools/timing stores with every ROI measurement of an input
python3 "$TOOL" identity "$R/level1/cg" class-w > "$TMP/id_c.json" 2>/dev/null; rc=$?
python3 - "$TMP/id_c.json" <<'PY' && [ $rc -eq 0 ] && ok "identity: NPB class-w -> its own binary, build_config, class header sha256, registry sha/git blob, complete" || bad "identity class-w (rc=$rc)"
import json, sys; d = json.load(open(sys.argv[1]))
assert d["schema"] == "hpcperf-workload-identity-1" and d["input_id"] == "class-w" and d["benchmark"] == "cg"
assert d["binary"] == "build/cg/cuda-classW/cg_cuda" and d["build_config"]["CLASS"] == "W"
assert d["build_files_sha256"]["level1/cg/inputs/npbparams.W.hpp"] and d["registry"]["sha256"] and d["registry"]["git_blob"]
assert d["workload"]["params"]["_build_config"]["CLASS"] == "W" and d["complete"] is True
PY
python3 "$TOOL" identity "$R/level2/sw4lite" pointsource-h0.02 > "$TMP/id_s.json" 2>/dev/null; rc=$?
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['selector']=='HPCPERF_SW4LITE_INPUT_ID' and d['workload']['files_sha256']['inputs/pointsource-h0p02.in'] and d['complete']" "$TMP/id_s.json" && [ $rc -eq 0 ] \
    && ok "identity: a deck input records its selector and the deck's sha256" || bad "identity sw4lite deck (rc=$rc)"
python3 "$TOOL" identity "$R/level2/sw4lite" no-such-input >/dev/null 2>&1; rc=$?
[ $rc -eq 2 ] && ok "identity: an unknown input id is refused (exit 2)" || bad "identity unknown id rc=$rc"
mkdir -p "$TMP/idmiss"; touch "$TMP/idmiss/hpcperf_env.sh"; mkdir -p "$TMP/idmiss/level1/m/data"
cat > "$TMP/idmiss/level1/m/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: m
level: 1
selector: null
default_input: a
entry: {kind: binary, path: build/m/m_bin}
timing: {scope: x, kind: total, unit: s, regex: '^time (?P<value>[0-9.]+) s$', select: only}
baseline: {quantities: [{name: pass_marker, regex: '^PASS$', compare: {rule: present}}]}
coverage: {status: SINGLE_INPUT, reason: test registry}
inputs:
  - {id: a, case: c, variant: default, source: {kind: upstream-file, upstream: x}, params: {}, args: ["build/m/data/gone.bin"], backends_validated: [cuda]}
  - {id: b, case: c, variant: build-config, input_form: compile-time, materialized: false, build_config: {CLASS: C}, source: {kind: upstream-parameterized, upstream: x}, params: {}, args: [], backends_validated: []}
EOF
python3 "$TOOL" identity "$TMP/idmiss/level1/m" a > "$TMP/id_m.json" 2>/dev/null; rc=$?
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['complete'] is False and d['arg_files_sha256']['build/m/data/gone.bin'] is None" "$TMP/id_m.json" && [ $rc -eq 3 ] \
    && ok "identity: a missing argument file -> complete false, exit 3 (no timing result for that input)" || bad "identity missing file rc=$rc"
python3 "$TOOL" identity "$TMP/idmiss/level1/m" b >/dev/null 2>&1; rc=$?
[ $rc -eq 3 ] && ok "identity: an unmaterialized compile-time input -> exit 3" || bad "identity unmaterialized rc=$rc"
# ---- 8l. repository-relative file arguments of a binary entry are passed as absolute paths (measure runs in the run dir)
mkdir -p "$TMP/relarg/build/fake"; printf '#!/bin/sh\nexit 0\n' > "$TMP/relarg/build/fake/fake_bin"; chmod +x "$TMP/relarg/build/fake/fake_bin"
mkdir -p "$TMP/relarg/level1/relarg/data"; echo x > "$TMP/relarg/level1/relarg/data/in.txt"
cat > "$TMP/relarg/level1/relarg/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: relarg
level: 1
selector: null
default_input: a
entry: {kind: binary, path: build/fake/fake_bin}
timing: {scope: x, kind: total, unit: s, regex: '^time (?P<value>[0-9.]+) s$', select: only}
baseline: {quantities: [{name: pass_marker, regex: '^PASS$', compare: {rule: present}}]}
inputs:
  - {id: a, case: c, variant: default, source: {kind: upstream-file, upstream: x}, params: {}, args: ["-f", "level1/relarg/data/in.txt", "-n", "8192", "level1/relarg/data/missing.txt"], files: [data/in.txt], backends_validated: [cuda]}
EOF
python3 - "$R" "$TMP/relarg" <<'PY' && ok "binary entry: an existing repo-relative path argument becomes absolute; other arguments (numbers, missing paths) are passed verbatim" || bad "repo-relative argument resolution"
import sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
from pathlib import Path
root = Path(sys.argv[2]); doc = hi.load(str(root / "level1/relarg")); inp = hi.get_input(doc, "a")
cmd, env, exe = hi.build_command(doc, inp, root, root / "level1/relarg", 1)
assert cmd[2] == str(root / "level1/relarg/data/in.txt"), cmd
assert cmd[4] == "8192" and cmd[5] == "level1/relarg/data/missing.txt", cmd
assert hi.workload_identity(doc, inp)["args"][1] == "level1/relarg/data/in.txt"
PY
# ---- 8m. measure stops after a timed-out run (the remaining repetitions are not started; the record says so)
mkdir -p "$TMP/slow/build/fake" "$TMP/slow/level1/slow"; touch "$TMP/slow/hpcperf_env.sh"; printf '#!/bin/sh\nsleep 3\necho "time 1.0 s"\necho PASS\n' > "$TMP/slow/build/fake/slow_bin"; chmod +x "$TMP/slow/build/fake/slow_bin"
sed -e 's/benchmark: relarg/benchmark: slow/' -e 's#build/fake/fake_bin#build/fake/slow_bin#' -e 's/args: \[.*\], files: \[data\/in.txt\], /args: [], /' "$TMP/relarg/level1/relarg/inputs.yaml" > "$TMP/slow/level1/slow/inputs.yaml"
python3 "$TOOL" measure "$TMP/slow/level1/slow" a --out "$TMP/slow_out" --warmup 1 --reps 3 --timeout 1 >/dev/null 2>&1; rc=$?
python3 - "$TMP/slow_out/measurement.json" <<'PY' && ok "measure: a timed-out warm-up (rc 124) stops the measurement -- 1 run recorded, 'aborted' note, exit 1" || bad "measure timeout abort (rc=$rc): $(python3 -c "import json,sys; d=json.load(open('$TMP/slow_out/measurement.json')); print(len(d['runs']), d.get('aborted'))" 2>&1)"
import json, sys; d = json.load(open(sys.argv[1]))
assert len(d["runs"]) == 1 and d["runs"][0]["exit_code"] == 124 and "timeout" in d.get("aborted", ""), (len(d["runs"]), d.get("aborted"))
assert d["summary"]["run_completed"] is False
PY
[ $rc -eq 1 ] || bad "measure timeout abort exit code $rc (expected 1)"

# ---- 8k. the shared run.sh selector helper (hpcperf_apply_input): knobs exported, args collected, conflicts refused
mkdir -p "$TMP/sel/level2/selapp"
cat > "$TMP/sel/level2/selapp/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: selapp
level: 2
selector: HPCPERF_SELAPP_INPUT
default_input: big
entry: {kind: run.sh, path: level2/selapp/run.sh}
timing: {scope: x, kind: total, unit: s, regex: '^time (?P<value>[0-9.]+) s$', select: only}
baseline: {quantities: [{name: pass_marker, regex: '^PASS$', compare: {rule: present}}]}
inputs:
  - {id: big, case: c, variant: default, source: {kind: upstream-parameterized, upstream: x}, params: {n: 256}, env: {SELAPP_N: "256", HPCPERF_SCALE_MODE: weak}, args: ["--extra", "1"], backends_validated: [cuda]}
EOF
: > "$TMP/sel/hpcperf_env.sh"; mkdir -p "$TMP/sel/level1" "$TMP/sel/tools/inputs"; cp "$TOOL" "$TMP/sel/tools/inputs/hpcperf_inputs.py"
sel_out="$(cd "$TMP/sel" && bash -c 'source "'"$R"'/tools/inputs/hpcperf_input_selector.sh"; unset SELAPP_N HPCPERF_SCALE_MODE; export HPCPERF_SELAPP_INPUT=big; hpcperf_apply_input level2/selapp HPCPERF_SELAPP_INPUT && echo "N=$SELAPP_N MODE=$HPCPERF_SCALE_MODE ID=$HPCPERF_INPUT_ID ARGS=${HPCPERF_INPUT_ARGS[*]}"' 2>&1 | noise)"
grep -q 'N=256 MODE=weak ID=big ARGS=--extra 1' <<<"$sel_out" && ok "selector helper: knobs exported, args collected, input id recorded" || bad "selector helper: $sel_out"
sel_out="$(cd "$TMP/sel" && bash -c 'source "'"$R"'/tools/inputs/hpcperf_input_selector.sh"; export SELAPP_N=128 HPCPERF_SELAPP_INPUT=big; hpcperf_apply_input level2/selapp HPCPERF_SELAPP_INPUT; echo "rc=$?"' 2>&1 | noise)"
grep -q 'mutually exclusive' <<<"$sel_out" && grep -q 'rc=2' <<<"$sel_out" && ok "selector helper: a conflicting pre-set knob is refused (exit 2)" || bad "selector helper conflict: $sel_out"
sel_out="$(cd "$TMP/sel" && bash -c 'source "'"$R"'/tools/inputs/hpcperf_input_selector.sh"; export HPCPERF_SELAPP_INPUT=nope; hpcperf_apply_input level2/selapp HPCPERF_SELAPP_INPUT; echo "rc=$?"' 2>&1 | noise)"
grep -q 'rc=2' <<<"$sel_out" && ok "selector helper: unknown id -> exit 2" || bad "selector helper unknown: $sel_out"
sel_out="$(cd "$TMP/sel" && bash -c 'source "'"$R"'/tools/inputs/hpcperf_input_selector.sh"; unset HPCPERF_SELAPP_INPUT; hpcperf_apply_input level2/selapp HPCPERF_SELAPP_INPUT; echo "rc=$? ID=${HPCPERF_INPUT_ID:-none}"' 2>&1 | noise)"
grep -q 'rc=0 ID=none' <<<"$sel_out" && ok "selector helper: without the selector nothing changes" || bad "selector helper noop: $sel_out"

# ---- 9. measure end-to-end on a fake benchmark (no GPU): exit codes, FAIL-with-exit-0, stale logs, record-only ----
FR="$TMP/fakerepo"; mkdir -p "$FR/level1/fake" "$FR/level1/fakerec" "$FR/build/fake"; : > "$FR/hpcperf_env.sh"
cat > "$FR/build/fake/fake_bin" <<'EOF'
#!/bin/bash
case "${FAKE_MODE:-ok}" in
  ok)      echo "time 1.500 s"; echo "energy 42.000000"; echo "PASS" ;;
  exit1)   echo "starting"; exit 1 ;;
  failmark) echo "time 1.500 s"; echo "energy 42.000000"; echo "FAIL" ;;
  nan)     echo "time 1.500 s"; echo "energy nan"; echo "PASS" ;;
  notimer) echo "energy 42.000000"; echo "PASS" ;;
esac
EOF
chmod +x "$FR/build/fake/fake_bin"
cat > "$FR/level1/fake/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: fake
level: 1
selector: null
default_input: a
entry: {kind: binary, path: build/fake/fake_bin}
timing: {scope: fake timer, kind: total, unit: s, regex: '^time (?P<value>[0-9.]+) s$', select: only}
baseline:
  quantities:
    - {name: energy, regex: '^energy (?P<value>\S+)$', select: only, compare: {rule: rel, tol: 1.0e-6}}
    - {name: pass_marker, regex: '^PASS$', compare: {rule: present}}
    - {name: fail_marker, regex: '^FAIL$', compare: {rule: absent}}
inputs:
  - {id: a, case: c, variant: default, source: {kind: custom, derivation: test}, params: {}, args: [], backends_validated: []}
EOF
sed -e 's/^benchmark: fake$/benchmark: fakerec/' -e "s/compare: {rule: rel, tol: 1.0e-6}/compare: {rule: record}/" -e '/pass_marker/d' -e '/fail_marker/d' "$FR/level1/fake/inputs.yaml" > "$FR/level1/fakerec/inputs.yaml"
mrun() { python3 "$TOOL" measure "$FR/level1/$1" a --out "$TMP/m_$2" --warmup 1 --reps 2 --timeout 30 >"$TMP/m_$2.out" 2>&1; echo $?; }
rc=$(FAKE_MODE=ok mrun fake ok)
[ "$rc" -eq 0 ] && grep -q 'run_completed=True timing_ok=True timing_status=NATIVE native_check=PASS baseline_saved=True comparison_rules=READY' "$TMP/m_ok.out" && [ -f "$TMP/m_ok/baseline.json" ] && ok "measure: healthy fake run -> completed, native PASS, baseline saved, rules READY" || bad "measure ok: rc=$rc $(cat "$TMP/m_ok.out")"
rc=$(FAKE_MODE=exit1 mrun fake exit1)
[ "$rc" -eq 1 ] && grep -q 'run_completed=False timing_ok=False' "$TMP/m_exit1.out" && [ ! -f "$TMP/m_exit1/baseline.json" ] && grep -q '"main_compute_s": null' "$TMP/m_exit1/rep1/result.json" && ok "measure: binary exits 1 -> run_completed=False, no timer value, no baseline, exit 1" || bad "measure exit1: rc=$rc $(cat "$TMP/m_exit1.out")"
rc=$(FAKE_MODE=failmark mrun fake failmark)
grep -q 'native_check=FAIL' "$TMP/m_failmark.out" && grep -q 'baseline_saved=False' "$TMP/m_failmark.out" && grep -q 'run_completed=True' "$TMP/m_failmark.out" && ok "measure: exit 0 but 'FAIL' printed -> run_completed=True, native_check=FAIL, baseline NOT saved" || bad "measure failmark: rc=$rc $(cat "$TMP/m_failmark.out")"
rc=$(FAKE_MODE=nan mrun fake nan)
grep -q 'baseline_self_consistent=False' "$TMP/m_nan.out" && grep -q '"value": null' "$TMP/m_nan/rep1/result.json" && ok "measure: 'energy nan' -> quantity has no value, baseline not self-consistent" || bad "measure nan: rc=$rc $(cat "$TMP/m_nan.out")"
rc=$(FAKE_MODE=notimer mrun fake notimer)
[ "$rc" -eq 1 ] && grep -q 'timing_ok=False' "$TMP/m_notimer.out" && grep -q 'no matching line' "$TMP/m_notimer/rep1/result.json" && ! grep -q '"main_compute_s": [0-9]' "$TMP/m_notimer/rep1/result.json" && ok "measure: no timer line -> timing_ok=False, wall time never substituted, exit 1" || bad "measure notimer: rc=$rc"
# stale log: a previous run's stdout.log in the run directory must never be read
mkdir -p "$TMP/m_stale/rep1"; printf 'time 9.999 s\nenergy 42.000000\nPASS\n' > "$TMP/m_stale/rep1/stdout.log"
rc=$(FAKE_MODE=exit1 mrun fake stale)
! grep -q '9.999' "$TMP/m_stale/rep1/stdout.log" && grep -q '"main_compute_s": null' "$TMP/m_stale/rep1/result.json" && grep -q '"exit_code": 1' "$TMP/m_stale/rep1/result.json" && ok "measure: stale stdout.log from an earlier run is removed, not reused" || bad "measure stale: rc=$rc $(head -5 "$TMP/m_stale/rep1/result.json" 2>/dev/null)"
rc=$(FAKE_MODE=ok mrun fakerec rec)
grep -q 'comparison_rules=NONE' "$TMP/m_rec.out" && grep -q 'NEEDS_VALIDATION=energy' "$TMP/m_rec.out" && grep -q 'native_check=NONE' "$TMP/m_rec.out" && ok "measure: record-only rules -> comparison_rules=NONE, NEEDS_VALIDATION listed, native_check=NONE (never PASS)" || bad "measure record-only: $(cat "$TMP/m_rec.out")"
python3 "$TOOL" compare "$FR/level1/fakerec" "$TMP/m_rec/baseline.json" "$TMP/m_rec/rep2/stdout.log" >/dev/null 2>&1; rc=$?
[ $rc -eq 3 ] && ok "compare: record-only baseline vs a later run -> exit 3, not 0" || bad "compare record-only rc=$rc"
python3 "$TOOL" compare "$FR/level1/fakerec" "$TMP/m_rec/baseline.json" "$TMP/m_rec/rep1/stdout.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "same output file" "$TMP/e" && ok "compare: baseline.json's own source log as candidate -> refused" || bad "compare same log rc=$rc"
python3 "$TOOL" status "$FR/level1/fakerec" "$TMP/m_rec/measurement.json" 2>/dev/null | grep -q 'NEEDS_VALIDATION=energy' && ok "status: re-derives the vocabulary from measurement.json" || bad "status subcommand"

# ---- 10. acceptance semantics of compare: exit 0 only for a COMPLETE, passing science comparison ----
# 10.1 one rule passes (dofs) and one fails (cg_iterations 99 != 100): the whole comparison fails (exit 1, FAIL)
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$FX/hipbone_99_iterations.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x for x in d['checks']}; assert d['verdict']=='FAIL' and not d['ok'] and not d['verified'] and c['dofs']['ok'] and not c['cg_iterations']['ok'] and d['failed']==['cg_iterations']" "$TMP/c.json" 2>/dev/null \
    && ok "acceptance: dofs passes + cg_iterations fails -> exit 1, verdict FAIL (a pass never outweighs a failure)" || bad "acceptance 10.1: rc=$rc $(cat "$TMP/c.json")"
# 10.2 configuration checks pass (iterations, DOFs, initial residual) but the REQUIRED final result is only recorded:
#      exit 3 / INCOMPLETE -- never 0, even though nothing failed (the real hipBone registry)
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_baseline.json" "$FX/hipbone_nx24_p14.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x for x in d['checks']}; assert d['ok'] and not d['complete'] and not d['verified'] and d['verdict']=='INCOMPLETE' and d['required_pending']==['r_norm_final'] and c['cg_iterations']['ok'] and c['dofs']['ok'] and c['r_norm_initial']['ok'] and c['r_norm_initial']['role']=='diagnostic'" "$TMP/c.json" 2>/dev/null \
    && ok "acceptance: iterations/DOFs/initial residual pass, final residual only recorded -> exit 3, verdict INCOMPLETE, required_pending=[r_norm_final]" || bad "acceptance 10.2: rc=$rc $(cat "$TMP/c.json")"
# 10.3 every REQUIRED result verified, one DIAGNOSTIC quantity only recorded -> exit 0 / PASS; a missing diagnostic is noted, not a failure
mkdir -p "$FR/level1/fakediag"
cat > "$FR/level1/fakediag/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: fakediag
level: 1
selector: null
default_input: a
entry: {kind: binary, path: build/fake/fake_bin}
timing: {scope: fake timer, kind: total, unit: s, regex: '^time (?P<value>[0-9.]+) s$', select: only}
baseline:
  quantities:
    - {name: energy, role: required, regex: '^energy (?P<value>\S+)$', select: only, compare: {rule: rel, tol: 1.0e-6}}
    - {name: pass_marker, role: required, regex: '^PASS$', compare: {rule: present}}
    - {name: iterations, role: diagnostic, regex: '^iterations (?P<value>\d+)$', select: only, compare: {rule: record}}
inputs:
  - {id: a, case: c, variant: default, source: {kind: custom, derivation: test}, params: {}, args: [], backends_validated: []}
EOF
printf 'time 1.500 s\nenergy 42.000000\niterations 17\nPASS\n' > "$TMP/diag_base.log"; printf 'time 1.400 s\nenergy 42.000010\niterations 19\nPASS\n' > "$TMP/diag_cand.log"; printf 'time 1.400 s\nenergy 42.000010\nPASS\n' > "$TMP/diag_nodiag.log"
python3 "$TOOL" extract "$FR/level1/fakediag" "$TMP/diag_base.log" > "$TMP/dq.json" 2>/dev/null
mkbase "$FR/level1/fakediag" a "$TMP/dq.json" > "$TMP/diag_baseline.json"
python3 "$TOOL" compare "$FR/level1/fakediag" "$TMP/diag_baseline.json" "$TMP/diag_cand.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 0 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='PASS' and d['verified'] and d['complete'] and d['diagnostic_recorded']==['iterations'] and d['required_pending']==[]" "$TMP/c.json" 2>/dev/null \
    && ok "acceptance: required energy (rel 1e-6) + marker pass, diagnostic iterations recorded (17 -> 19) -> exit 0, verdict PASS" || bad "acceptance 10.3: rc=$rc $(cat "$TMP/c.json")"
python3 "$TOOL" compare "$FR/level1/fakediag" "$TMP/diag_baseline.json" "$TMP/diag_nodiag.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 0 ] && grep -q '"diagnostic_missing": \[' "$TMP/c.json" && grep -q '"iterations"' "$TMP/c.json" && ok "acceptance: a missing DIAGNOSTIC field is reported (diagnostic_missing) but does not fail the comparison" || bad "acceptance 10.3b: rc=$rc"
printf 'time 1.400 s\nenergy 42.001000\niterations 19\nPASS\n' > "$TMP/diag_bad.log"
python3 "$TOOL" compare "$FR/level1/fakediag" "$TMP/diag_baseline.json" "$TMP/diag_bad.log" >/dev/null 2>&1; rc=$?
[ $rc -eq 1 ] && ok "acceptance: the same registry with the required energy off by 2.4e-5 -> exit 1 (a failure is never downgraded to incomplete)" || bad "acceptance 10.3c: rc=$rc"
# 10.4 PARTIAL propagates through CLI exit code, JSON, measure summary, status line and a shell caller -- never PASS
mkdir -p "$FR/level1/fakepartial"
cat > "$FR/level1/fakepartial/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: fakepartial
level: 1
selector: null
default_input: a
entry: {kind: binary, path: build/fake/fake_bin}
timing: {scope: fake timer, kind: total, unit: s, regex: '^time (?P<value>[0-9.]+) s$', select: only}
baseline:
  quantities:
    - {name: pass_marker, role: required, regex: '^PASS$', compare: {rule: present}}
    - {name: energy, role: required, regex: '^energy (?P<value>\S+)$', select: only, compare: {rule: record}}
inputs:
  - {id: a, case: c, variant: default, source: {kind: custom, derivation: test}, params: {}, args: [], backends_validated: []}
EOF
rc=$(FAKE_MODE=ok mrun fakepartial partial)
grep -q 'comparison_rules=PARTIAL' "$TMP/m_partial.out" && grep -q 'baseline_verdict=INCOMPLETE' "$TMP/m_partial.out" && grep -q 'NEEDS_VALIDATION=energy' "$TMP/m_partial.out" && grep -q 'native_check=PASS' "$TMP/m_partial.out" \
    && ok "propagation: measure -> native_check=PASS (marker) but comparison_rules=PARTIAL, baseline_verdict=INCOMPLETE, NEEDS_VALIDATION=energy" || bad "propagation measure: $(cat "$TMP/m_partial.out")"
python3 -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; assert s['comparison_rules']=='PARTIAL' and s['baseline_verdict']=='INCOMPLETE' and s['needs_validation']==['energy'] and all(not c['verified'] for c in s['baseline_checks'])" "$TMP/m_partial/measurement.json" 2>/dev/null \
    && ok "propagation: measurement.json carries comparison_rules=PARTIAL, baseline_verdict=INCOMPLETE, every self-check verified=false" || bad "propagation json"
python3 "$TOOL" status "$FR/level1/fakepartial" "$TMP/m_partial/measurement.json" 2>/dev/null | grep -q 'comparison_rules=PARTIAL baseline_verdict=INCOMPLETE' && ok "propagation: status re-derives PARTIAL/INCOMPLETE" || bad "propagation status"
python3 "$TOOL" compare "$FR/level1/fakepartial" "$TMP/m_partial/baseline.json" "$TMP/m_partial/rep2/stdout.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && grep -q '"verdict": "INCOMPLETE"' "$TMP/c.json" && grep -q '"verified": false' "$TMP/c.json" && ok "propagation: compare CLI -> exit 3, JSON verdict INCOMPLETE / verified false" || bad "propagation cli rc=$rc"
caller_saw=none
if python3 "$TOOL" compare "$FR/level1/fakepartial" "$TMP/m_partial/baseline.json" "$TMP/m_partial/rep2/stdout.log" >/dev/null 2>&1; then caller_saw=PASS; else case $? in 0) caller_saw=PASS;; 1) caller_saw=FAIL;; 2) caller_saw=REFUSED;; 3) caller_saw=INCOMPLETE;; esac; fi
[ "$caller_saw" = INCOMPLETE ] && ok "propagation: a shell caller using 'if compare' does not take the PASS branch (sees INCOMPLETE)" || bad "propagation caller saw $caller_saw"
# 10.5 same input_id, different WORKLOAD (params) -> refused; same workload, different CODE identity -> compared normally
python3 - "$TMP/m_ok/baseline.json" > "$TMP/wl_diff.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); b["workload"]=dict(b["workload"]); b["workload"]["params"]={"n": 10}; print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/wl_diff.json" "$TMP/m_ok/rep2/stdout.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "differs in: params" "$TMP/e" && ok "identity: same input_id, baseline recorded with other params -> exit 2, refused (names the differing key)" || bad "identity workload rc=$rc $(cat "$TMP/e")"
python3 - "$TMP/m_ok/baseline.json" > "$TMP/code_diff.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); b["code_identity"]={"entry_sha256":"0000deadbeef","git":{"head":"optimized-branch","dirty":True}}; print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/code_diff.json" "$TMP/m_ok/rep2/stdout.log" >/dev/null 2>&1; rc=$?
[ $rc -eq 0 ] && ok "identity: same workload, different binary/git identity (an optimized build) -> compared normally, exit 0" || bad "identity code rc=$rc"
grep -q '"workload"' "$TMP/m_ok/baseline.json" && grep -q '"files_sha256"' "$TMP/m_ok/baseline.json" && grep -q 'informational only' "$TMP/m_ok/baseline.json" && ok "identity: baseline.json records workload (params/args/env/files sha256) and code identity separately" || bad "identity baseline fields"
python3 - "$TMP/hb_baseline.json" > "$TMP/hb_legacy.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); del b["workload"]; print(json.dumps(b))
PY
python3 "$TOOL" compare "$R/level2/hipbone" "$TMP/hb_legacy.json" "$TMP/hb_copy.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && grep -q 'no workload identity' "$TMP/c.json" && grep -q '"workload_status": "not-established"' "$TMP/c.json" && ok "identity: a baseline without workload identity (pre round 3) is shown but exit 3 INCOMPLETE, never PASS" || bad "identity legacy rc=$rc"

# ---- 11. workload identity gate: no formal PASS without an ESTABLISHED identity on both sides ----
# helper: a baseline JSON carrying the registry's workload identity (what `measure` writes)
# 11a. baseline lacks workload (a pre-round-3 record): shown, but exit 3 / INCOMPLETE -- never 0
python3 - "$TMP/m_ok/baseline.json" > "$TMP/wl_none.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); b.pop("workload", None); b.pop("workload_migration", None); print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/wl_none.json" "$TMP/m_ok/rep2/stdout.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['ok'] and not d['verified'] and d['verdict']=='INCOMPLETE' and d['workload_status']=='not-established' and '(workload identity not established)' in d['required_pending'] and d['checks']" "$TMP/c.json" 2>/dev/null \
    && ok "identity gate: baseline without workload -> values shown, exit 3 INCOMPLETE (workload_status=not-established), never PASS" || bad "identity gate 11a rc=$rc $(cat "$TMP/c.json")"
# 11b. candidate side unknown (no --input, baseline names no input): exit 3, not 0
python3 - "$TMP/m_ok/baseline.json" > "$TMP/wl_noinput.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); b.pop("input_id", None); print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/wl_noinput.json" "$TMP/m_ok/rep2/stdout.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && grep -q '"workload_status": "not-established"' "$TMP/c.json" && ok "identity gate: candidate workload unknown (no input id on either side) -> exit 3, not PASS" || bad "identity gate 11b rc=$rc"
# 11c. identity present but incomplete / empty
for variant in empty missing_files null_params; do
python3 - "$TMP/m_ok/baseline.json" "$variant" > "$TMP/wl_$variant.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); v=sys.argv[2]
if v=="empty": b["workload"]={}
elif v=="missing_files": b["workload"].pop("files_sha256")
elif v=="null_params": b["workload"]["params"]=None
print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/wl_$variant.json" "$TMP/m_ok/rep2/stdout.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && grep -q '"workload_status": "not-established"' "$TMP/c.json" && ok "identity gate: workload $variant -> exit 3 INCOMPLETE" || bad "identity gate 11c $variant rc=$rc"
done
# 11d. deleting the identity from a MISMATCHING baseline turns a refusal (2) into INCOMPLETE (3), never into 0
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/wl_diff.json" "$TMP/m_ok/rep2/stdout.log" >/dev/null 2>&1; rc1=$?
python3 - "$TMP/wl_diff.json" > "$TMP/wl_diff_stripped.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); del b["workload"]; print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/wl_diff_stripped.json" "$TMP/m_ok/rep2/stdout.log" >/dev/null 2>&1; rc2=$?
[ $rc1 -eq 2 ] && [ $rc2 -eq 3 ] && ok "identity gate: mismatching baseline refused (2); with its identity deleted -> 3, not 0" || bad "identity gate 11d rc1=$rc1 rc2=$rc2"
# 11e. a failing rule still fails (1) even when the identity is not established
printf 'time 1.500 s\nenergy 43.000000\nPASS\n' > "$TMP/wl_badcand.log"
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/wl_none.json" "$TMP/wl_badcand.log" >/dev/null 2>&1; rc=$?
[ $rc -eq 1 ] && ok "identity gate: identity not established AND energy off -> exit 1 (failure is never masked as incomplete)" || bad "identity gate 11e rc=$rc"
# 11f. migration with trusted evidence (the measurement.json the baseline came from) -> new file, then exit 0
python3 "$TOOL" migrate-baseline "$FR/level1/fake" "$TMP/wl_none.json" --input a --evidence "$TMP/m_ok/measurement.json" --note "test migration" --out "$TMP/wl_migrated.json" >"$TMP/mig.json" 2>"$TMP/e"; rc=$?
[ $rc -eq 0 ] && grep -q '"workload_migration"' "$TMP/wl_migrated.json" && grep -q '"source"' "$TMP/wl_migrated.json" && grep -q 'test migration' "$TMP/wl_migrated.json" && [ -f "$TMP/wl_none.json" ] && ! grep -q '"workload"' "$TMP/wl_none.json" \
    && ok "migration: identity attached from the evidence measurement into a NEW file with source/evidence/basis; the old record is untouched" || bad "migration 11f rc=$rc $(cat "$TMP/e")"
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/wl_migrated.json" "$TMP/m_ok/rep2/stdout.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 0 ] && grep -q '"workload_status": "established"' "$TMP/c.json" && grep -q 'migrated:' "$TMP/c.json" && ok "migration: the migrated record compares formally (exit 0, workload established, migration source shown)" || bad "migration compare rc=$rc"
python3 "$TOOL" migrate-baseline "$FR/level1/fake" "$TMP/wl_none.json" --input a --evidence "$TMP/m_ok/measurement.json" --out "$TMP/wl_migrated.json" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -ne 0 ] && grep -q 'not overwriting' "$TMP/e" && ok "migration: never overwrites an existing migration record" || bad "migration overwrite rc=$rc"
# 11g. migration is refused when the evidence does not fit (other input id / other registry file / other command)
python3 - "$TMP/m_ok/measurement.json" > "$TMP/ev_bad.json" <<'PY'
import json,sys; m=json.load(open(sys.argv[1])); m["input_id"]="b"; print(json.dumps(m))
PY
python3 "$TOOL" migrate-baseline "$FR/level1/fake" "$TMP/wl_none.json" --input a --evidence "$TMP/ev_bad.json" --out "$TMP/wl_mig_bad.json" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -ne 0 ] && grep -q "migration refused" "$TMP/e" && [ ! -f "$TMP/wl_mig_bad.json" ] && ok "migration: evidence naming another input id -> refused, nothing written" || bad "migration 11g rc=$rc $(cat "$TMP/e")"
python3 - "$TMP/m_ok/measurement.json" > "$TMP/ev_bad2.json" <<'PY'
import json,sys; m=json.load(open(sys.argv[1])); m["inputs_yaml_sha256"]="0"*64; print(json.dumps(m))
PY
python3 "$TOOL" migrate-baseline "$FR/level1/fake" "$TMP/wl_none.json" --input a --evidence "$TMP/ev_bad2.json" --out "$TMP/wl_mig_bad2.json" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -ne 0 ] && grep -q "inputs_yaml_sha256" "$TMP/e" && ok "migration: evidence recorded under another inputs.yaml with a dirty/unknown git tree -> refused (entry at run time not recoverable)" || bad "migration 11g2 rc=$rc"
# a clean commit whose registry entry equals the current one is accepted as evidence (real repo history: hipbone coral2-nx24-p14 at c6efde5)
if git -C "$R" cat-file -e c6efde5:level2/hipbone/inputs.yaml 2>/dev/null; then
python3 - "$TMP/hb_legacy.json" "$FX/hipbone_nx24_p14.log" "$R" > "$TMP/hb_ev.json" <<'PY'
import json,sys,hashlib
print(json.dumps({"benchmark":"hipbone","input_id":"coral2-nx24-p14","inputs_yaml_sha256":"not-the-current-sha","selector":{"HPCPERF_HIPBONE_INPUT":"coral2-nx24-p14"},
                  "command":["bash","run.sh","CUDA"],"git":{"head":"c6efde5","dirty":False},"runs":[{"label":"rep1","log":sys.argv[2]}],"started_utc":"2026-09-21T00:00:00Z"}))
PY
python3 - "$TMP/hb_legacy.json" "$FX/hipbone_nx24_p14.log" > "$TMP/hb_legacy2.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); b["log"]=sys.argv[2]; print(json.dumps(b))
PY
python3 "$TOOL" migrate-baseline "$R/level2/hipbone" "$TMP/hb_legacy2.json" --input coral2-nx24-p14 --evidence "$TMP/hb_ev.json" --out "$TMP/hb_migrated.json" >"$TMP/mig.json" 2>"$TMP/e"; rc=$?
[ $rc -eq 0 ] && grep -q 'clean commit c6efde5' "$TMP/hb_migrated.json" && ok "migration: registry file changed since the run, but the entry at the run's clean commit equals the current one (git show) -> accepted, basis recorded" || bad "migration git-history rc=$rc $(cat "$TMP/e")"
else skip=$((skip+1)); echo "skip migration git-history case (commit not in this clone)"; fi
# dirty run + changed registry: refused without --manual-basis; accepted with --registry-commit whose entry equals now AND a stated basis (recorded as kind manual)
if git -C "$R" cat-file -e c6efde5:level2/hipbone/inputs.yaml 2>/dev/null; then
python3 - "$TMP/hb_ev.json" > "$TMP/hb_ev_dirty.json" <<'PY'
import json,sys; e=json.load(open(sys.argv[1])); e["git"]={"head":"c6efde5","dirty":True}; print(json.dumps(e))
PY
python3 "$TOOL" migrate-baseline "$R/level2/hipbone" "$TMP/hb_legacy2.json" --input coral2-nx24-p14 --evidence "$TMP/hb_ev_dirty.json" --out "$TMP/hb_mig_dirty.json" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -ne 0 ] && grep -q "registry-commit" "$TMP/e" && [ ! -f "$TMP/hb_mig_dirty.json" ] && ok "migration: dirty run + changed registry without a named commit/basis -> refused" || bad "migration dirty rc=$rc $(cat "$TMP/e")"
python3 "$TOOL" migrate-baseline "$R/level2/hipbone" "$TMP/hb_legacy2.json" --input coral2-nx24-p14 --evidence "$TMP/hb_ev_dirty.json" --registry-commit c6efde5 --out "$TMP/hb_mig_dirty.json" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -ne 0 ] && grep -q "manual-basis" "$TMP/e" && ok "migration: dirty run + named commit but no stated basis -> refused" || bad "migration dirty no-basis rc=$rc $(cat "$TMP/e")"
python3 "$TOOL" migrate-baseline "$R/level2/hipbone" "$TMP/hb_legacy2.json" --input coral2-nx24-p14 --evidence "$TMP/hb_ev_dirty.json" --registry-commit c6efde5 --manual-basis "test: run.sh echoed the args; entry unchanged" --out "$TMP/hb_mig_dirty.json" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 0 ] && grep -q '"kind": "manual"' "$TMP/hb_mig_dirty.json" && grep -q 'entry unchanged' "$TMP/hb_mig_dirty.json" && grep -q '"registry_commit_checked": "c6efde5"' "$TMP/hb_mig_dirty.json" && grep -q '"run_log_lines"' "$TMP/hb_mig_dirty.json" \
    && ok "migration: dirty run + named commit (entry equal) + stated basis -> accepted as kind=manual, basis/commit/log evidence recorded" || bad "migration dirty manual rc=$rc $(cat "$TMP/e")"
else skip=$((skip+1)); echo "skip manual migration case"; fi
# 11h. upstream reference bound to a known input (controlled adaptation) -> comparable; bound elsewhere -> refused; unbound -> incomplete
python3 - "$TMP/wl_none.json" > "$TMP/ref_bound.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); b["reference_binding"]={"kind":"upstream-reference","bound_input":"a","source":"fake upstream log","evidence":"deck/size/version read from the log header","adapted_by":"tests/run_all.sh"}; print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/ref_bound.json" "$TMP/m_ok/rep2/stdout.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 0 ] && grep -q '"comparison_kind": "upstream-reference"' "$TMP/c.json" && ok "reference binding: upstream reference bound to this input with evidence -> comparable (exit 0, kind upstream-reference)" || bad "reference binding rc=$rc"
python3 - "$TMP/ref_bound.json" > "$TMP/ref_other.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); b["reference_binding"]["bound_input"]="other"; print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/ref_other.json" "$TMP/m_ok/rep2/stdout.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "bound to input 'other'" "$TMP/e" && ok "reference binding: bound to another input -> exit 2, refused" || bad "reference binding other rc=$rc"
python3 - "$TMP/ref_bound.json" > "$TMP/ref_noev.json" <<'PY'
import json,sys; b=json.load(open(sys.argv[1])); b["reference_binding"].pop("evidence"); print(json.dumps(b))
PY
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/ref_noev.json" "$TMP/m_ok/rep2/stdout.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && grep -q 'lacks evidence' "$TMP/c.json" && ok "reference binding: binding without evidence -> exit 3, not PASS" || bad "reference binding noev rc=$rc"
# 11i. self-consistency never counts the baseline run against itself
python3 -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; assert s['baseline_from_run']=='rep1' and s['independent_runs_compared']==1 and all(c['run']!='rep1' for c in s['baseline_checks'])" "$TMP/m_ok/measurement.json" 2>/dev/null \
    && ok "self-consistency: baseline_from_run=rep1, independent_runs_compared=1 (rep2 only) -- the baseline is not compared with itself" || bad "self-consistency fields"

# ---- 12. Quicksilver: what compare actually covers (real registry, real-format fixture) ----
python3 "$TOOL" extract "$R/level2/quicksilver" "$FX/quicksilver_two_tables.log" > "$TMP/qsq.json" 2>/dev/null
mkbase "$R/level2/quicksilver" p1-profile-8c-100k-20s "$TMP/qsq.json" > "$TMP/qs_baseline.json"
python3 "$TOOL" compare "$R/level2/quicksilver" "$TMP/qs_baseline.json" "$FX/quicksilver_two_tables.log" >"$TMP/c.json" 2>/dev/null; rc=$?
# the last-cycle tallies are compared exactly (deterministic build: the deck seed is never used by the
# transport, every run of an input reproduces census / segments / scalar flux bit for bit)
[ $rc -eq 0 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x for x in d['checks']}; assert d['verdict']=='PASS' and d['required_pending']==[] and c['final_cycle_scalar_flux']['rule']=='exact' and c['final_cycle_scalar_flux']['ok'] and all(c[k]['ok'] for k in ('pass_ratios','pass_facet','pass_no_loss','pass_fluence','fail_marker','final_cycle_census','final_cycle_num_seg'))" "$TMP/c.json" 2>/dev/null \
    && ok "quicksilver coverage: identical log -> native checks ok and the exact tally comparison verifies the scalar flux -> exit 0 PASS" || bad "quicksilver coverage control rc=$rc $(cat "$TMP/c.json")"
# change the extracted science result (scalar flux x 1.5) but keep every PASS:: line -> the exact rule catches it
sed -E 's/^(\s+19\s.*\s)5\.918521e\+05(\s)/\18.877782e+05\2/' "$FX/quicksilver_two_tables.log" > "$TMP/qs_flux_changed.log"
grep -q '8.877782e+05' "$TMP/qs_flux_changed.log" || bad "quicksilver fixture edit did not apply"
python3 "$TOOL" compare "$R/level2/quicksilver" "$TMP/qs_baseline.json" "$TMP/qs_flux_changed.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); c={x['name']:x for x in d['checks']}; assert (not d['ok']) and d['verdict']=='FAIL' and d['failed']==['final_cycle_scalar_flux'] and abs(c['final_cycle_scalar_flux']['value']-887778.2)<1 and abs(c['final_cycle_scalar_flux']['baseline']-591852.1)<1" "$TMP/c.json" 2>/dev/null \
    && ok "quicksilver coverage: scalar flux changed x1.5 with all PASS:: lines kept -> detected: exit 1 FAIL on final_cycle_scalar_flux (591852.1 -> 887778.2)" || bad "quicksilver coverage flux rc=$rc $(cat "$TMP/c.json")"
sed -e '/^PASS:: Fluence/d' "$FX/quicksilver_two_tables.log" > "$TMP/qs_nofluence.log"
python3 "$TOOL" compare "$R/level2/quicksilver" "$TMP/qs_baseline.json" "$TMP/qs_nofluence.log" >"$TMP/c.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && grep -q '"failed": \[' "$TMP/c.json" && grep -q '"pass_fluence"' "$TMP/c.json" && ok "quicksilver coverage: a missing upstream PASS:: line -> exit 1 FAIL (the native checks are what is verified)" || bad "quicksilver coverage marker rc=$rc"

# ---- 13. invalidated measurements (INVALIDATED.json) are never compared, migrated, counted ----
rm -rf "$TMP/m_inv"; cp -r "$TMP/m_ok" "$TMP/m_inv"
sed -i "s#$TMP/m_ok/#$TMP/m_inv/#g" "$TMP/m_inv/baseline.json" "$TMP/m_inv/measurement.json"
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/m_inv/baseline.json" "$TMP/m_ok/rep2/stdout.log" >/dev/null 2>&1; rc0=$?
echo '{"schema": "hpcperf-invalidation-1", "reason": "test: the registry args never reached the program"}' > "$TMP/m_inv/INVALIDATED.json"
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/m_inv/baseline.json" "$TMP/m_ok/rep2/stdout.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc0 -eq 0 ] && [ $rc -eq 2 ] && grep -q "baseline is invalidated" "$TMP/e" \
    && ok "invalidation: a baseline that verified (exit 0) is refused once its measurement is invalidated (exit 2)" || bad "invalidation compare baseline rc0=$rc0 rc=$rc $(cat "$TMP/e")"
python3 "$TOOL" compare "$FR/level1/fake" "$TMP/m_ok/baseline.json" "$TMP/m_inv/rep2/stdout.log" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "candidate log is invalidated" "$TMP/e" && ok "invalidation: an invalidated run log is refused as a candidate (exit 2)" || bad "invalidation compare candidate rc=$rc"
python3 "$TOOL" migrate-baseline "$FR/level1/fake" "$TMP/wl_none.json" --input a --evidence "$TMP/m_inv/measurement.json" --out "$TMP/wl_mig_inv.json" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -ne 0 ] && [ ! -e "$TMP/wl_mig_inv.json" ] && grep -q "invalidated" "$TMP/e" && ok "invalidation: migrate-baseline refuses invalidated evidence, writes nothing" || bad "invalidation migrate rc=$rc"
out="$(python3 "$TOOL" status "$FR/level1/fake" "$TMP/m_inv/measurement.json" 2>&1)"; rc=$?
[ $rc -eq 3 ] && case "$out" in INVALIDATED*) true ;; *) false ;; esac && ok "invalidation: status reports INVALIDATED (exit 3), no verdict" || bad "invalidation status rc=$rc $out"
mkdir -p "$TMP/mdir/level1-fake"; rm -rf "$TMP/mdir/level1-fake/a"; cp -r "$TMP/m_inv" "$TMP/mdir/level1-fake/a"
python3 - "$TMP/mdir" "$FR/level1/fake" <<'PY' && ok "invalidation: the audit loads an invalidated measurement as INVALIDATED, not completed, no verdict" || bad "invalidation audit"
import sys, os
sys.path.insert(0, os.path.join(os.environ.get("R", "."), "tools", "inputs"))
import hpcperf_inputs_audit as au
m = au.load_measurement(sys.argv[1], 1, "fake", "a", sys.argv[2])
assert m["invalidated"] and not m["run_completed"] and m["timing_status"] == "INVALIDATED" and m["baseline_verdict"] is None and m["native_check"] is None, m
PY

# ---- 14. a redefined input (remhos periodic-hexagon-p0: order 3 made explicit) ----
printf 'Final mass u:  0.3884079556\nMax value u:   0.7994561099\nMass loss u:   1.0e-12\n' > "$TMP/rh_o2.log"
python3 "$TOOL" extract "$R/level2/remhos" "$TMP/rh_o2.log" --input periodic-hexagon-p0 > "$TMP/rh_q.json" 2>/dev/null
mkbase "$R/level2/remhos" periodic-hexagon-p0 "$TMP/rh_q.json" > "$TMP/rh_base_cur.json"
python3 - "$TMP/rh_base_cur.json" > "$TMP/rh_base_o2.json" <<'PY'
import json, sys; b = json.load(open(sys.argv[1])); w = b["workload"]
assert w["args"][-2:] == ["-o", "3"], w["args"]
w["args"] = w["args"][:-2]; w["params"].pop("o")          # the definition before order 3 was made explicit
print(json.dumps(b))
PY
python3 "$TOOL" compare "$R/level2/remhos" "$TMP/rh_base_o2.json" "$TMP/rh_o2.log" --input periodic-hexagon-p0 >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "not the candidate's workload" "$TMP/e" && ok "redefined input: a baseline of the old (order 2) workload is refused for the order-3 input (exit 2)" || bad "redefined input: old baseline rc=$rc $(cat "$TMP/e")"
if [ -x "$R/build/level2/remhos/cuda/remhos" ]; then
    SH_DIR="$TMP/rh_shim"; mkdir -p "$SH_DIR"
    for t in mpirun mpiexec srun; do printf '#!/bin/sh\necho "%s" >> "%s/hit"\nexit 97\n' "$t" "$SH_DIR" > "$SH_DIR/$t"; chmod +x "$SH_DIR/$t"; done
    for id in periodic-hexagon-p0 periodic-square-p5; do
        cmd="$(PATH="$SH_DIR:$PATH" HPCPERF_DRY_RUN=1 HPCPERF_REMHOS_INPUT=$id bash "$R/level2/remhos/run.sh" CUDA 2>&1 | grep 'command:')"
        n_o="$(printf '%s\n' "$cmd" | tr ' ' '\n' | grep -c '^-o$')"
        last="$(printf '%s\n' "$cmd" | tr ' ' '\n' | grep -A1 '^-o$' | tail -1)"
        [ "$n_o" = 1 ] && [ "$last" = 3 ] && [ ! -e "$SH_DIR/hit" ] && ok "remhos run.sh $id: exactly one -o in the command, value 3 (dry run, nothing started)" \
            || bad "remhos run.sh $id: $n_o x -o, value '$last', shims hit: $(cat "$SH_DIR/hit" 2>/dev/null)"
    done
else
    skip=$((skip+1)); echo "skip remhos run.sh -o count (not built)"
fi

# ---- 15. correctness checks (inputs.yaml `check:`, `check`, file-sourced quantities, `near`, verdict) ----
CK="$TMP/ck"; mkdir -p "$CK/build/fake" "$CK/level1/ck" "$CK/shared"; touch "$CK/hpcperf_env.sh"
# the fake benchmark: prints a result line, records whether the timing switch was set, writes result.txt
# into its cwd and one file per run into a shared directory; FAKE_RC forces its exit code
cat > "$CK/build/fake/ck_bin" <<'EOF'
#!/bin/sh
echo "args: $*"
echo "verify=${HPCPERF_SKIP_VERIFY:-unset}"
echo "value 42" > result.txt
echo "shared $$ $*" > "$FAKE_SHARED/out_$$.txt"
[ "${FAKE_NOPASS:-}" = 1 ] || echo "RESULT OK"
exit "${FAKE_RC:-0}"
EOF
chmod +x "$CK/build/fake/ck_bin"
cat > "$CK/level1/ck/verify.py" <<'EOF'
import os, subprocess, sys
r = subprocess.run([sys.argv[1]] + sys.argv[2:], capture_output=True, text=True)
mode = os.environ.get("FAKE_CHECK", "pass")
if mode == "pass": print("PASS: verified " + " ".join(sys.argv[2:]))
elif mode == "silent": pass
elif mode == "fail": print("FAIL: mismatch")
elif mode == "exit1": print("PASS: printed but"); sys.exit(1)
EOF
cat > "$CK/level1/ck/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: ck
level: 1
selector: null
default_input: a
entry: {kind: binary, path: build/fake/ck_bin}
timing: {kind: none, status: NEEDS_TIMING_SUPPORT, reason: fake}
baseline:
  quantities:
  - {name: ok_line, regex: '^RESULT OK$', compare: {rule: present}}
  - {name: file_value, regex: '^value (?P<value>\d+)$', source: {file: result.txt}, compare: {rule: exact}}
  - {name: shared_marker, regex: '^shared ', source: {file: 'outputs/out_*.txt', select_file: newest}, compare: {rule: present}}
  - {name: bad_marker, regex: '^BAD', source: {file: 'outputs/out_*.txt', select_file: newest}, compare: {rule: absent}}
coverage: {status: MULTI_INPUT}
check:
  kind: standalone
  command: [python3, '{bench_dir}/verify.py', '{exe}', '{args}']
  outputs: [{glob: '{repo}/shared/out_*.txt', new: true}]
  pass_regex: '^PASS: verified'
  fail_regex: '^FAIL'
  basis: fake checker for the tests
  covers: all
inputs:
  - {id: a, case: c, variant: default, source: {kind: upstream-file, upstream: x}, params: {n: 7, tag: seven}, args: [level1/ck/verify.py, '7'], backends_validated: [cuda]}
  - id: b
    case: c
    variant: size
    source: {kind: upstream-file, upstream: x}
    params: {n: 8}
    args: ['8']
    backends_validated: [cuda]
    check:
      kind: post_run
      run_env: {HPCPERF_SKIP_VERIFY: null}
      outputs: [{glob: '{repo}/shared/out_*.txt', new: true}]
      pass_regex: '^RESULT OK$'
      fail_regex: '^RESULT BAD'
      basis: the program's own line
      covers: [file_value]
  - id: c
    case: c
    variant: size
    source: {kind: upstream-file, upstream: x}
    params: {n: 9}
    args: ['9']
    backends_validated: [cuda]
    check: {kind: none, reason: nothing to check yet}
  - id: d
    case: c
    variant: size
    source: {kind: upstream-file, upstream: x}
    params: {n: 10}
    args: ['10']
    backends_validated: [cuda]
    check:
      kind: post_run
      command: [python3, '{bench_dir}/verify.py', /bin/true, '{param:n}', '{arg:0}', '{log}', '{outputs}']
      outputs: [{glob: '{repo}/shared/out_*.txt', new: true}]
      pass_regex: '^PASS: verified'
      fail_regex: '^FAIL'
      basis: checker after the run, reads the run's outputs
      covers: all
EOF
python3 "$TOOL" validate "$CK/level1/ck" >/dev/null 2>&1 && ok "check: a registry with benchmark-level and per-input check blocks (standalone, post_run, none) validates" || bad "check registry invalid: $(python3 "$TOOL" validate "$CK/level1/ck" 2>&1 | noise)"
# schema negatives: each variant must be refused with a specific message
ckneg() {  # ckneg <label> <sed expr> <expected message>
    mkdir -p "$TMP/ckneg/level1/ck"; sed -e "$2" "$CK/level1/ck/inputs.yaml" > "$TMP/ckneg/level1/ck/inputs.yaml"
    out="$(python3 "$TOOL" validate "$TMP/ckneg/level1/ck" 2>&1 | noise || true)"
    grep -q -- "$3" <<<"$out" && ok "check schema: $1" || bad "check schema: $1 not refused: $out"
}
ckneg "unknown placeholder" "s/'{exe}', '{args}'/'{exe}', '{binary}'/" "unknown template placeholder {binary}"
ckneg "unknown parameter" "s/'{param:n}', '{arg:0}'/'{param:nope}', '{arg:0}'/" "no parameter 'nope'"
ckneg "argument index out of range" "s/'{param:n}', '{arg:0}'/'{param:n}', '{arg:5}'/" "only 1 argument"
ckneg "covers names an unknown quantity" "s/covers: \[file_value\]/covers: [no_such_quantity]/" "unknown quantity 'no_such_quantity'"
ckneg "kind none needs a reason" "s/check: {kind: none, reason: nothing to check yet}/check: {kind: none}/" "kind none needs a reason"
ckneg "standalone cannot set run_env" "s/^  covers: all\$/  covers: all\n  run_env: {X: '1'}/" "run_env applies to post_run"
ckneg "basis required" "s/  basis: fake checker for the tests/  basis: ''/" "check.basis missing"
ckneg "{log} only for post_run" "s/'{exe}', '{args}'/'{exe}', '{log}'/" "not available for this check kind"
ckneg "near needs value and tol" "s/compare: {rule: exact}}/compare: {rule: near, tol: 0.1}}/" "rule near needs value"
# dry run renders the templates without running anything
python3 "$TOOL" check "$CK/level1/ck" a --out "$TMP/ck_dry" --dry-run > "$TMP/ck_dry.json" 2>/dev/null; rc=$?
python3 - "$TMP/ck_dry.json" "$CK" <<'PY' && [ ! -e "$TMP/ck_dry" ] && ok "check --dry-run: {exe} {args} rendered (repository path absolute), nothing executed" || bad "check dry-run rc=$rc $(cat "$TMP/ck_dry.json")"
import json, sys; d = json.load(open(sys.argv[1])); ck = sys.argv[2]
assert d["dry_run"] and d["command"] == ["python3", f"{ck}/level1/ck/verify.py", f"{ck}/build/fake/ck_bin", f"{ck}/level1/ck/verify.py", "7"], d["command"]
assert d["outputs"] == [{"glob": f"{ck}/shared/out_*.txt", "new": True}], d["outputs"]
PY
python3 "$TOOL" check "$CK/level1/ck" d --out "$TMP/ck_dry2" --dry-run > "$TMP/ck_dry2.json" 2>/dev/null
python3 - "$TMP/ck_dry2.json" "$TMP/ck_dry2" <<'PY' && ok "check --dry-run: {param:n} {arg:0} {log} {outputs} rendered for a post_run checker" || bad "check dry-run d: $(cat "$TMP/ck_dry2.json")"
import json, sys; d = json.load(open(sys.argv[1])); o = sys.argv[2]
assert d["command"][2:] == ["/bin/true", "10", "10", f"{o}/run/stdout.log", f"{o}/outputs"], d["command"]
PY
# standalone: PASS / silent exit 0 / FAIL line / exit 1 with a PASS line / missing checker
export FAKE_SHARED="$CK/shared"
FAKE_CHECK=pass python3 "$TOOL" check "$CK/level1/ck" a --out "$TMP/ck_a" >/dev/null 2>&1; rc=$?
python3 - "$TMP/ck_a/check.json" <<'PY' && [ $rc -eq 0 ] && ok "check standalone: PASS line + exit 0 -> verdict PASS (exit 0), record carries workload, command, log sha256, outputs" || bad "check standalone PASS rc=$rc $(cat "$TMP/ck_a/check.json" 2>/dev/null | head -c 600)"
import json, sys; d = json.load(open(sys.argv[1]))
assert d["schema"] == "hpcperf-inputs-check-1" and d["verdict"] == "PASS" and d["matched_line"].startswith("PASS: verified") and d["kind"] == "standalone"
assert d["workload"]["params"]["n"] == 7 and d["check"]["exit_code"] == 0 and len(d["check"]["log_sha256"]) == 64 and d["run"] is None
assert d["covers"] == "all" and d["basis"] and d["git"] and d["started_utc"] and d["finished_utc"]
PY
FAKE_CHECK=silent python3 "$TOOL" check "$CK/level1/ck" a --out "$TMP/ck_a2" >/dev/null 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q '"verdict": "FAIL"' "$TMP/ck_a2/check.json" && grep -q "no pass line" "$TMP/ck_a2/check.json" && ok "check standalone: exit 0 without the pass line -> FAIL, not PASS" || bad "check silent rc=$rc"
FAKE_CHECK=fail python3 "$TOOL" check "$CK/level1/ck" a --out "$TMP/ck_a3" >/dev/null 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q '"matched_line": "FAIL: mismatch"' "$TMP/ck_a3/check.json" && ok "check standalone: a FAIL line -> FAIL with the line recorded" || bad "check fail-line rc=$rc"
FAKE_CHECK=exit1 python3 "$TOOL" check "$CK/level1/ck" a --out "$TMP/ck_a4" >/dev/null 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "checker exited 1" "$TMP/ck_a4/check.json" && ok "check standalone: exit 1 with a PASS line -> FAIL (the exit code wins)" || bad "check exit1 rc=$rc"
mkdir -p "$TMP/ckmiss/level1/ck" "$TMP/ckmiss/build/fake" "$TMP/ckmiss/shared"; cp "$CK/build/fake/ck_bin" "$TMP/ckmiss/build/fake/"; touch "$TMP/ckmiss/hpcperf_env.sh"
sed -e "s#\[python3, '{bench_dir}/verify.py', '{exe}', '{args}'\]#['{bench_dir}/no_such_checker', '{exe}']#" "$CK/level1/ck/inputs.yaml" > "$TMP/ckmiss/level1/ck/inputs.yaml"
FAKE_SHARED="$TMP/ckmiss/shared" python3 "$TOOL" check "$TMP/ckmiss/level1/ck" a --out "$TMP/ck_a5" >/dev/null 2>&1; rc=$?
[ $rc -eq 2 ] && grep -q '"verdict": "ERROR"' "$TMP/ck_a5/check.json" && ok "check standalone: a checker that cannot start -> ERROR (exit 2), never PASS" || bad "check missing checker rc=$rc"
python3 "$TOOL" check "$CK/level1/ck" c --out "$TMP/ck_c" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "has no correctness check (nothing to check yet)" "$TMP/e" && ok "check: an input with kind none is refused with its reason (exit 2)" || bad "check none rc=$rc $(cat "$TMP/e")"
# post_run: the program's own line; HPCPERF_SKIP_VERIFY never reaches the run; outputs collected (new files only)
echo "stale" > "$CK/shared/out_stale.txt"; touch -d '2000-01-01' "$CK/shared/out_stale.txt"
HPCPERF_SKIP_VERIFY=1 python3 "$TOOL" check "$CK/level1/ck" b --out "$TMP/ck_b" >/dev/null 2>&1; rc=$?
python3 - "$TMP/ck_b" <<'PY' && [ $rc -eq 0 ] && ok "check post_run: program pass line -> PASS; HPCPERF_SKIP_VERIFY unset for the run; only the run's new shared file collected (sha256 recorded)" || bad "check post_run b rc=$rc $(cat "$TMP/ck_b/check.json" 2>/dev/null | head -c 800)"
import json, os, sys; o = sys.argv[1]; d = json.load(open(os.path.join(o, "check.json")))
assert d["verdict"] == "PASS" and d["run"]["exit_code"] == 0 and d["run"]["skip_verify"] is False and d["check"]["note"]
assert "verify=unset" in open(d["run"]["log"]).read(), open(d["run"]["log"]).read()
outs = [x for x in d["outputs"] if "sha256" in x]
assert len(outs) == 1 and os.path.basename(outs[0]["source"]).startswith("out_") and not outs[0]["source"].endswith("out_stale.txt") and len(outs[0]["sha256"]) == 64, d["outputs"]
assert os.path.isfile(outs[0]["copied_to"])
PY
FAKE_RC=3 python3 "$TOOL" check "$CK/level1/ck" b --out "$TMP/ck_b2" >/dev/null 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "benchmark run exited 3" "$TMP/ck_b2/check.json" && ok "check post_run: benchmark exit 3 -> FAIL without reading its output" || bad "check post_run rc rc=$rc"
FAKE_NOPASS=1 python3 "$TOOL" check "$CK/level1/ck" b --out "$TMP/ck_b3" >/dev/null 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "no pass line" "$TMP/ck_b3/check.json" && ok "check post_run: run exit 0 without the pass line -> FAIL" || bad "check post_run nopass rc=$rc"
FAKE_CHECK=pass python3 "$TOOL" check "$CK/level1/ck" d --out "$TMP/ck_d" >/dev/null 2>&1; rc=$?
python3 - "$TMP/ck_d" <<'PY' && [ $rc -eq 0 ] && ok "check post_run with a checker: the run's log and outputs directory are handed to the checker" || bad "check post_run d rc=$rc $(cat "$TMP/ck_d/check.json" 2>/dev/null | head -c 600)"
import json, os, sys; o = sys.argv[1]; d = json.load(open(os.path.join(o, "check.json")))
assert d["verdict"] == "PASS" and d["run"]["exit_code"] == 0 and d["matched_line"] == f"PASS: verified 10 10 {o}/run/stdout.log {o}/outputs"
PY
# file-sourced quantities through measure (result.txt in the run directory, the shared file under outputs/)
python3 "$TOOL" measure "$CK/level1/ck" b --out "$TMP/ck_m" --warmup 0 --reps 2 --timeout 30 >/dev/null 2>&1; rc=$?
python3 - "$TMP/ck_m/measurement.json" <<'PY' && ok "file-sourced quantities: value read from result.txt, markers from the newest outputs/ file; baseline verdict PASS over the independent run" || bad "file-sourced measure rc=$rc $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['runs'][0].get('baseline_quantities'), d['runs'][0].get('outputs'), d['summary']['baseline_verdict'])" "$TMP/ck_m/measurement.json" 2>&1)"
import json, sys; d = json.load(open(sys.argv[1]))
q = d["runs"][0]["baseline_quantities"]
assert q["file_value"]["value"] == 42 and q["shared_marker"]["present"] and not q["bad_marker"]["present"] and "error" not in q["bad_marker"], q
assert d["summary"]["baseline_verdict"] == "PASS", d["summary"]["baseline_verdict"]
PY
python3 - "$R" "$CK/level1/ck" "$TMP/ck_m" <<'PY' && ok "file-sourced quantities: a missing source file is an error -- 'absent' does not pass on it, compare fails" || bad "missing source file accepted"
import json, os, sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
from pathlib import Path
doc = hi.load(sys.argv[2]); inp = hi.get_input(doc, "b")
log = Path(sys.argv[3]) / "rep1" / "stdout.log"
cur = hi.extract(doc, log, inp, run_dir=Path(sys.argv[3]) / "nowhere")
assert cur["bad_marker"].get("error") and cur["file_value"]["value"] is None, cur
b = json.load(open(Path(sys.argv[3]) / "baseline.json"))
res = hi.compare(doc, b["quantities"], cur, inp)
assert not res["ok"] and "bad_marker" in res["failed"] and "file_value" in res["failed"], res["failed"]
PY
# the near rule: a reference constant with a relative tolerance (no baseline needed)
python3 - "$R" <<'PY' && ok "near rule: |v - value| <= tol |value| passes, beyond it fails, and it needs no baseline value" || bad "near rule"
import sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
doc = {"baseline": {"quantities": [{"name": "l2", "regex": "x", "compare": {"rule": "near", "value": 0.00355178, "tol": 1e-3}}]}}
ok_ = hi.compare(doc, {}, {"l2": {"value": 0.003554}}, None); bad_ = hi.compare(doc, {}, {"l2": {"value": 0.00360}}, None)
assert ok_["verdict"] == "PASS" and ok_["checks"][0]["reference"] == 0.00355178, ok_
assert bad_["verdict"] == "FAIL" and bad_["checks"][0]["rel_err"] > 1e-3, bad_
assert hi.native_check(doc, {"l2": {"value": 0.003554}})["status"] == "PASS"
PY
# the combined verdict (correctness_verdict / verdict sub-command)
python3 - "$R" "$CK/level1/ck" "$TMP/ck_a/check.json" <<'PY' && ok "correctness_verdict: FAIL wins; compare PASS is PASS; INCOMPLETE + covering check PASS is PASS; non-covering / ERROR / stale checks leave INCOMPLETE" || bad "correctness_verdict"
import copy, json, sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
doc = hi.load(sys.argv[2]); inp = hi.get_input(doc, "a"); chk = json.load(open(sys.argv[3]))
V = lambda cv, pend, c: hi.correctness_verdict(doc, inp, cv, pend, c)["verdict"]
assert V("FAIL", [], chk) == "FAIL" and V("PASS", [], dict(chk, verdict="FAIL")) == "FAIL"
assert V("PASS", [], None) == "PASS" and V("INCOMPLETE", ["q"], chk) == "PASS"           # covers all
assert V("INCOMPLETE", ["q"], dict(chk, covers=["other"])) == "INCOMPLETE" and V("INCOMPLETE", ["q"], dict(chk, covers=["q"])) == "PASS"
assert V("NONE", None, chk) == "PASS" and V("NONE", None, None) == "INCOMPLETE" and V("INCOMPLETE", ["q"], dict(chk, verdict="ERROR")) == "INCOMPLETE"
stale = copy.deepcopy(chk); stale["workload"]["params"]["n"] = 99
r = hi.correctness_verdict(doc, inp, "INCOMPLETE", ["q"], stale); assert r["verdict"] == "INCOMPLETE" and r["check_stale"], r
PY
python3 "$TOOL" verdict "$CK/level1/ck" b --measurement "$TMP/ck_m/measurement.json" --check "$TMP/ck_b/check.json" > "$TMP/v.json" 2>/dev/null; rc=$?
[ $rc -eq 0 ] && grep -q '"verdict": "PASS"' "$TMP/v.json" && ok "verdict sub-command: measurement PASS + check PASS -> PASS (exit 0)" || bad "verdict rc=$rc $(cat "$TMP/v.json")"
python3 "$TOOL" verdict "$CK/level1/ck" b --check "$TMP/ck_b2/check.json" > "$TMP/v.json" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && grep -q '"verdict": "FAIL"' "$TMP/v.json" && ok "verdict sub-command: a failed check -> FAIL (exit 1)" || bad "verdict fail rc=$rc"
python3 "$TOOL" verdict "$CK/level1/ck" c > "$TMP/v.json" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && grep -q '"verdict": "INCOMPLETE"' "$TMP/v.json" && ok "verdict sub-command: nothing measured, no check -> INCOMPLETE (exit 3)" || bad "verdict incomplete rc=$rc"
python3 "$TOOL" verdict "$CK/level1/ck" a --check "$TMP/ck_b/check.json" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 2 ] && grep -q "not a check record of ck/a" "$TMP/e" && ok "verdict sub-command: another input's check record is refused" || bad "verdict wrong input rc=$rc"
# the audit reads check records: <checks>/<bench>/<input>/check.json
mkdir -p "$TMP/ckaudit/ck/a" "$TMP/ckaudit/ck/b"; cp "$TMP/ck_a/check.json" "$TMP/ckaudit/ck/a/"; cp "$TMP/ck_b2/check.json" "$TMP/ckaudit/ck/b/"
python3 - "$R" "$CK" "$TMP/ckaudit" <<'PY' && ok "audit --checks: per-input has_check / check verdict / combined verdict (a PASS, b FAIL, c INCOMPLETE without a check)" || bad "audit checks"
import sys, os; sys.path.insert(0, os.path.join(sys.argv[1], "tools", "inputs")); import hpcperf_inputs_audit as au
rows = au.audit(sys.argv[2], None, {}, sys.argv[3]); r = [x for x in rows if x["benchmark"] == "ck"][0]
assert r["has_check"] == {"a": True, "b": True, "c": False, "d": True}, r["has_check"]
assert r["checks"]["a"]["verdict"] == "PASS" and r["checks"]["b"]["verdict"] == "FAIL" and "c" not in r["checks"]
assert r["verdicts"] == {"a": "PASS", "b": "FAIL", "c": "INCOMPLETE", "d": "INCOMPLETE"}, r["verdicts"]
assert r["verdict_counts"] == {"PASS": 1, "INCOMPLETE": 2, "FAIL": 1}
PY
unset FAKE_SHARED
# real registries: the wired checks render, the closed-form and channel_shuffle rules behave
python3 "$TOOL" check "$R/level1/bfs" graphgen196608-s1 --out "$TMP/ck_bfs" --dry-run > "$TMP/ck_bfs.json" 2>/dev/null; rc=$?
python3 - "$TMP/ck_bfs.json" "$R" <<'PY' && ok "bfs: check renders the golden check (post_run, capture dir in run_env, {input_id} expanded, covers all) -- no verify.py CPU recomputation" || bad "bfs check render rc=$rc $(cat "$TMP/ck_bfs.json")"
import json, sys; d = json.load(open(sys.argv[1])); R = sys.argv[2]
assert d["kind"] == "post_run" and d["command"][:3] == ["python3", f"{R}/tools/golden/hpcperf_golden.py", "check"], d["command"]
assert d["command"][3] == f"{R}/level1/bfs" and d["command"][4] == "graphgen196608-s1", d["command"]
assert d["run_env"]["HPCPERF_GOLDEN_DUMP"].endswith("/golden-capture") and not any("verify.py" in c for c in d["command"]), d
PY
python3 "$TOOL" check "$R/level1/hotspot" g1024-p2-t2-ex2 --out "$TMP/ck_hs" --dry-run > "$TMP/ck_hs.json" 2>/dev/null
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['kind']=='post_run' and d['command'][2]=='check' and d['command'][4]=='g1024-p2-t2-ex2', d['command']" "$TMP/ck_hs.json" && ok "hotspot: check renders the golden check of the input" || bad "hotspot check render: $(cat "$TMP/ck_hs.json")"
python3 "$TOOL" check "$R/level2/examinimd" snap-ta06a --out "$TMP/x" --dry-run > "$TMP/snap.json" 2>"$TMP/e"; rc=$?
[ $rc -eq 0 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['command'][1].endswith('validate_snap.py') and d['command'][-1]=='100', d['command']" "$TMP/snap.json" \
    && ok "examinimd: the SNAP input's per-input check overrides the LJ check with validate_snap.py (initial state, completeness)" || bad "examinimd snap rc=$rc $(head -c 300 "$TMP/e")"
for d in level1/bfs level1/hotspot level1/srad_v1 level1/gaussian_elimination level1/channel_shuffle level2/haccabanapm level2/examinimd level2/exacmech level2/kripke level2/comb level2/branson level2/exampm level2/p3_vlp4d level2/p3_heat3d level2/miniem level2/cabanapic level2/hipbone level2/miniweather level2/quicksilver level2/shaw level1/ao_bench; do
    python3 "$TOOL" validate "$R/$d" >/dev/null 2>&1 || bad "validate $d after the correctness wiring: $(python3 "$TOOL" validate "$R/$d" 2>&1 | noise | head -3)"
done; ok "every registry touched by the correctness wiring validates"
printf 'Elapsed time: 1.5 [s]\nL2_norm: 0.00355178\n' > "$TMP/h3.log"
python3 "$TOOL" extract "$R/level2/p3_heat3d" "$TMP/h3.log" --input n512-1000 > "$TMP/h3.json" 2>/dev/null
python3 - "$R" "$TMP/h3.json" "$TMP/h3.log" <<'PY' && ok "p3_heat3d: L2_norm is a required 'near' quantity against the closed form (0.00355178 passes, 0.0036 fails, upstream-documented value)" || bad "p3_heat3d near rule"
import json, sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
from pathlib import Path
doc = hi.load(sys.argv[1] + "/level2/p3_heat3d"); inp = hi.get_input(doc, "n512-1000")
cur = json.load(open(sys.argv[2])); assert cur["l2_norm"]["value"] == 0.00355178
assert hi.compare(doc, {}, cur, inp)["verdict"] == "PASS"
assert hi.compare(doc, {}, {"l2_norm": {"value": 0.0036}, "elapsed_line": {"present": True}}, inp)["verdict"] == "FAIL"
el = {"present": True}
assert hi.native_check(doc, {"l2_norm": {"value": 0.00013108}, "elapsed_line": el}, hi.get_input(doc, "n1024-200"))["status"] == "PASS"
assert hi.native_check(doc, {"l2_norm": {"value": 0.017546}, "elapsed_line": el}, hi.get_input(doc, "n256-1000"))["status"] == "PASS"
assert hi.native_check(doc, {"l2_norm": {"value": 0.0180}, "elapsed_line": el}, hi.get_input(doc, "n256-1000"))["status"] == "FAIL"
PY
printf '(N=1 C=32 W=224 H=224)\nAverage time of channel shuffle (NHWC): 0.1 (ms)\nAverage time of channel shuffle (NCHW): 0.2 (ms)\n' > "$TMP/cs_ok.log"
printf '(N=1 C=32 W=224 H=224)\n' > "$TMP/cs_skip.log"
# channel_shuffle (golden, 2026-10-26): the check compares all 24 outputs with the frozen reference (sha256), so a
# skipped or aborted sweep (upstream's int numel overflows at N=16, C=512, W=H=512; cudaMalloc fails; exit 0) misses
# outputs and fails; the one-time CPU validation of make recognises the aborted sweep by its own line
python3 - "$R" <<'PY' && ok "channel_shuffle: golden check of all 24 outputs (hash mode, exact); make's CPU validation fails on a mismatch or an aborted sweep" || bad "channel_shuffle golden rules"
import re, sys; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
doc = hi.load(sys.argv[1] + "/level1/channel_shuffle"); inp = hi.get_input(doc, "nhwc-n1-c32-g2-w224-h224-rep1")
ck = hi.check_of(doc, inp); g = doc["golden"]
assert ck["kind"] == "post_run" and "hpcperf_golden.py" in ck["command"][1] and ck["run_env"]["HPCPERF_GOLDEN_MODE"] == "hash", ck
assert g["mode"] == "hash" and g["outputs"][0]["count"] == 24 and g["outputs"][0]["rule"]["metric"] == "exact", g
fail = g["cpu_check"]["fail_regex"]
assert re.search(fail, "Device memory allocation failed. Exit"), fail
assert re.search(fail, "Failed to pass channel shuffle (NCHW) check"), fail
assert not re.search(fail, "Average time of channel shuffle (NCHW): 0.2 (ms)"), fail
PY
if [ -x "$R/build/gaussian_elimination/cuda/gaussian_elimination_cuda" ]; then :; fi
python3 - "$R" <<'PY' && ok "gaussian_elimination verify.py: the -s branch rebuilds create_matrix's Toeplitz system (a[i][j] = 10 exp(-0.01|i-j|), b = 1) and accepts the exact solution" || bad "gaussian verify -s branch"
import os, subprocess, sys, tempfile, numpy as np
R = sys.argv[1]; n = 16
idx = np.arange(n); a = 10.0 * np.exp(-0.01 * np.abs(idx[:, None] - idx[None, :])); x = np.linalg.solve(a, np.ones(n))
d = tempfile.mkdtemp(); exe = os.path.join(d, "fake_gauss")
open(exe, "w").write("#!/bin/sh\necho 'Create matrix internally in parse, size = 16'\necho 'The final solution is: '\necho '" + " ".join(f"{v:.12g}" for v in x) + "'\n"); os.chmod(exe, 0o755)
r = subprocess.run(["python3", f"{R}/level1/gaussian_elimination/verify.py", exe, "-s", "16"], capture_output=True, text=True)
assert r.returncode == 0 and r.stdout.startswith("PASS: residual"), r.stdout + r.stderr
open(exe, "w").write("#!/bin/sh\necho 'The final solution is: '\necho '" + " ".join("1.0" for _ in x) + "'\n"); os.chmod(exe, 0o755)
r = subprocess.run(["python3", f"{R}/level1/gaussian_elimination/verify.py", exe, "-s", "16"], capture_output=True, text=True)
assert r.returncode == 1 and r.stdout.startswith("FAIL: residual"), r.stdout
PY
python3 - "$R" <<'PY' && ok "comb check_run.py: clean proc + summary files PASS; a mismatch line, a missing summary or no test-comm phase FAIL" || bad "comb check_run.py"
import os, subprocess, sys, tempfile
R = sys.argv[1]
def run(files):
    d = tempfile.mkdtemp()
    for n, c in files.items(): open(os.path.join(d, n), "w").write(c)
    r = subprocess.run(["python3", f"{R}/level2/comb/check_run.py", d], capture_output=True, text=True); return r.returncode, r.stdout
ok = {"Comb_07_proc0000": "Starting test Comm mpi\ntest-comm:  num 1 avg 0.3 s\n", "Comb_07_summary": "Args x\ntest-comm:  num 1 avg 0.37 s min 0.37 s max 0.37 s\n", "Comb_07_summary.csv": "x"}
assert run(ok)[0] == 0 and "PASS: Comb halo check" in run(ok)[1]
bad = dict(ok); bad["Comb_07_proc0000"] = "test pre-comm 0x1 1 zone 5(1 2 3) g5(1 2 3) = 3.000000 expected -1.000000 next 7.000000\n"
assert run(bad)[0] == 1 and "1 halo value mismatch" in run(bad)[1]
assert run({"Comb_07_proc0000": ok["Comb_07_proc0000"]})[0] == 1
nosum = dict(ok); nosum["Comb_07_summary"] = "Args x\nbench-comm: num 1\n"; assert run(nosum)[0] == 1 and "test-comm" in run(nosum)[1]
PY
python3 - "$R" <<'PY' && ok "branson check_log.py: conservation within 1e-9 with GPU transport PASSes; a violated balance, a CPU fallback or a missing FOM line FAILs; --steps N enforced" || bad "branson check_log.py"
import os, subprocess, sys, tempfile
R = sys.argv[1]
def log(rad="1.0e-12", gpu=True, fom=True, steps=2):
    s = ""
    for i in range(steps):
        s += "Step: %d\n" % (i + 1) + ("Transferring 25 cell(s) to the GPU\n" if gpu else "GPU kernel not available\n")
        s += "Emission E: 1.0e3\nSource E: 0.0\nPre census E: 2.0e2\nPre mat E: 5.0e3\nPost mat E: 5.1e3\nAbsorption E: 1.0e2\nExit E: 1.0\n"
        s += "Radiation conservation: %s\nMaterial conservation: 1.0e-12\n" % rad
        s += "   0   1.5000   0.1   0.2\n   1   1.2000   0.1   0.2\n"          # T_e rows (cell, T_e, ...)
    if fom: s += "Total Photons transported: 100\nPhotons Per Second (FOM): 1.0e6\n"
    d = tempfile.mkdtemp(); p = os.path.join(d, "run.log"); open(p, "w").write(s); return p
def run(*args):
    r = subprocess.run(["python3", f"{R}/level2/branson/check_log.py"] + list(args), capture_output=True, text=True); return r.returncode, r.stdout
assert run("gpu", log())[0] == 0 and "PASS: branson log check (gpu)" in run("gpu", log())[1]
assert run("gpu", log(rad="1.0e-4"))[0] == 1 and run("gpu", log(gpu=False))[0] == 1 and run("gpu", log(fom=False))[0] == 1
assert run("gpu", log(steps=2), "--steps", "5")[0] == 1 and run("gpu", log(steps=5), "--steps", "5")[0] == 0
assert run("cmp", log(), log())[0] == 0
PY


# ---- 16. second-pass correctness checks: branson reference, exampm final state / dumps, shaw norms, vlp4d nrj, aobench image, quicksilver seed scatter ----
P2="$TMP/p2"; mkdir -p "$P2"
# branson check_log.py cmp: energies, T_e and the transported photon count of two logs
bransonlog() {  # $1 file  $2 photons  $3 post-mat E
printf 'Step: 1 of 1\nEmission E: 1.0\nSource E: 0.0\nPre census E: 0.5\nPre mat E: 2.0\nAbsorption E: 0.3\nExit E: 0.1\nPost mat E: %s\nRadiation conservation: 1e-13\nMaterial conservation: 1e-13\n 3 cell(s) to the GPU\n  0  1.5000  0.2  0.3\n  1  1.4000  0.2  0.3\nTotal Photons transported: %s\nPhotons Per Second (FOM): 1.0\n' "$3" "$2" > "$1"
}
bransonlog "$P2/b_gpu.log" 100000 2.10; bransonlog "$P2/b_cpu.log" 101000 2.12; bransonlog "$P2/b_cpu_far.log" 120000 2.12
python3 "$R/level2/branson/check_log.py" cmp "$P2/b_gpu.log" "$P2/b_cpu.log" > "$P2/b1.out" 2>&1; rc1=$?
python3 "$R/level2/branson/check_log.py" cmp "$P2/b_gpu.log" "$P2/b_cpu_far.log" > "$P2/b2.out" 2>&1; rc2=$?
[ $rc1 -eq 0 ] && grep -q "^PASS: branson log check (cmp)" "$P2/b1.out" && grep -q "final-step photons transported: GPU 100000  CPU 101000" "$P2/b1.out" \
    && [ $rc2 -eq 1 ] && grep -q "transported photon count differs" "$P2/b2.out" \
    && ok "branson check_log.py cmp: energies / T_e / transported photons within the margins pass; a 20 % photon-count difference fails" \
    || bad "branson cmp rc1=$rc1 rc2=$rc2 $(tail -2 "$P2/b1.out" "$P2/b2.out" | tr '\n' '|')"
# the hohlraum decks print no per-cell temperature table: the T_e criterion does not apply, energies and
# the photon count are still compared (a table on one side only stays an error)
sed '/^  [0-9]  [0-9.]*  0\.2  0\.3$/d; /cell(s) to the GPU/d' "$P2/b_gpu.log" > "$P2/b_gpu_note.log"
sed '/^  [0-9]  [0-9.]*  0\.2  0\.3$/d; /cell(s) to the GPU/d' "$P2/b_cpu.log" > "$P2/b_cpu_note.log"
python3 "$R/level2/branson/check_log.py" cmp "$P2/b_gpu_note.log" "$P2/b_cpu_note.log" > "$P2/b3.out" 2>&1; rc3=$?
python3 "$R/level2/branson/check_log.py" cmp "$P2/b_gpu.log" "$P2/b_cpu_note.log" > "$P2/b4.out" 2>&1; rc4=$?
[ $rc3 -eq 0 ] && grep -q "no per-cell temperature table" "$P2/b3.out" && [ $rc4 -eq 1 ] && grep -q "T_e cell count differs" "$P2/b4.out" \
    && ok "branson check_log.py cmp: no T_e table in either log -> criterion not applicable, PASS on energies and photons; a table on one side only -> FAIL" \
    || bad "branson cmp without T_e rc3=$rc3 rc4=$rc4 $(tail -2 "$P2/b3.out" "$P2/b4.out" | tr '\n' '|')"
bash -n "$R/level2/branson/generate_reference.sh" && python3 -m py_compile "$R/level2/branson/check_reference.py" && ok "branson generate_reference.sh / check_reference.py: valid" || bad "branson reference scripts syntax"
python3 "$TOOL" check "$R/level2/branson" hohlraum-multi-node --out "$P2/b_dry" --dry-run 2>/dev/null | python3 -c "
import json, sys; d = json.load(sys.stdin)
assert d['command'][:2] == ['python3', '$R/level2/branson/check_reference.py'] and d['command'][2].endswith('/run/stdout.log') and d['command'][3] == '--deck' and d['command'][4].endswith('/level2/branson/inputs/3D_hohlraum_multi_node.xml'), d
assert not any('generate_reference' in str(x) or 'cpu-ref' in str(x) for x in d['command']), d
" && ok "branson check: the frozen-reference checker gets the run's log and the registered deck; no reference generation in the command (dry run)" || bad "branson check dry-run"
# exampm: the final-state line -> rules (count exact, bounds, volume within 1 %); dumps checker refuses an empty directory
printf 'Time 0.000000 / 0.250000\nExaMPM final state: step 250 time 0.25 particles 15400000 initial 15400000 pos_min 0.0012 pos_max 0.9876 volume_ratio 1.0004 v_mean 0.1 -0.2 -0.3 x_mean 0.5 0.5 0.31\n' > "$P2/ex_ok.log"
sed 's/particles 15400000 initial/particles 15399999 initial/' "$P2/ex_ok.log" > "$P2/ex_lost.log"
sed 's/volume_ratio 1.0004/volume_ratio 1.02/' "$P2/ex_ok.log" > "$P2/ex_vol.log"
sed 's/pos_max 0.9876/pos_max 1.5/' "$P2/ex_ok.log" > "$P2/ex_out.log"
python3 "$TOOL" extract "$R/level2/exampm" "$P2/ex_ok.log" --input dambreak-0.005 > "$P2/ex_q.json" 2>/dev/null
mkbase "$R/level2/exampm" dambreak-0.005 "$P2/ex_q.json" > "$P2/ex_base.json"
python3 "$TOOL" compare "$R/level2/exampm" "$P2/ex_base.json" "$P2/ex_ok.log" --input dambreak-0.005 > "$P2/ex_c1.json" 2>/dev/null; rc1=$?
python3 "$TOOL" compare "$R/level2/exampm" "$P2/ex_base.json" "$P2/ex_lost.log" --input dambreak-0.005 > /dev/null 2>&1; rc2=$?
python3 "$TOOL" compare "$R/level2/exampm" "$P2/ex_base.json" "$P2/ex_vol.log" --input dambreak-0.005 > /dev/null 2>&1; rc3=$?
python3 "$TOOL" compare "$R/level2/exampm" "$P2/ex_base.json" "$P2/ex_out.log" --input dambreak-0.005 > /dev/null 2>&1; rc4=$?
[ $rc1 -eq 0 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='PASS' and not d['required_pending'], d" "$P2/ex_c1.json" \
    && [ $rc2 -eq 1 ] && [ $rc3 -eq 1 ] && [ $rc4 -eq 1 ] \
    && ok "exampm final-state rules: identical state PASS (no pending required quantity); a lost particle, a 2 % volume change and a particle outside the box each FAIL" \
    || bad "exampm final-state rules rc=$rc1/$rc2/$rc3/$rc4"
for id in dambreak-0.01 dambreak-0.05-upstream; do
    python3 "$TOOL" extract "$R/level2/exampm" "$P2/ex_ok.log" --input $id 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['particles_final']['value']==15400000 and d['volume_ratio']['value']==1.0004, d" \
        && ok "exampm $id: the same final-state quantities apply" || bad "exampm $id quantities"
done
python3 "$TOOL" extract "$R/level2/exampm" "$P2/ex_ok.log" --input freefall-0.01 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); assert set(d)=={'last_time_line'}, d" \
    && ok "exampm freefall-0.01: keeps the benchmark-level quantities (the box of the free fall is not the unit cube)" || bad "exampm freefall quantities"
mkdir -p "$P2/nodumps"; python3 "$R/level2/exampm/check_dambreak.py" "$P2/nodumps" > "$P2/db.out" 2>&1; rc=$?
[ $rc -eq 1 ] && grep -q "^FAIL: exampm dam-break check" "$P2/db.out" && grep -q "at least 2 expected" "$P2/db.out" \
    && ok "exampm check_dambreak.py: no dumps -> FAIL (nothing verified)" || bad "check_dambreak.py empty dir rc=$rc $(cat "$P2/db.out")"
python3 "$TOOL" check "$R/level2/exampm" dambreak-0.01 --out "$P2/ex_dry" --dry-run 2>/dev/null | python3 -c "
import json, sys; d = json.load(sys.stdin)
assert d['outputs'][0]['new'] is True and d['outputs'][0]['glob'].endswith('build/level2/exampm/cuda/run/particles_*.h5') and d['command'][-2:] == ['--min-dumps', '2'], d
" && ok "exampm check: only the dumps written by this run are captured (new: true), checker gets the outputs directory (dry run)" || bad "exampm check dry-run"
# shaw: final-state norms, exact
printf 'hpcperf final state: nrm2(vp) = 1.2345678901234567e-03 nrm2(sp) = 9.8765432109876543e+01\nloopTime = 1.5\n' > "$P2/sh_ok.log"
sed 's/9.8765432109876543e+01/9.8765432109876700e+01/' "$P2/sh_ok.log" > "$P2/sh_diff.log"   # differs in the 15th digit
python3 "$TOOL" extract "$R/level2/shaw" "$P2/sh_ok.log" --input prem-500x2500 > "$P2/sh_q.json" 2>/dev/null
mkbase "$R/level2/shaw" prem-500x2500 "$P2/sh_q.json" > "$P2/sh_base.json"
python3 "$TOOL" compare "$R/level2/shaw" "$P2/sh_base.json" "$P2/sh_ok.log" --input prem-500x2500 > "$P2/sh_c.json" 2>/dev/null; rc1=$?
python3 "$TOOL" compare "$R/level2/shaw" "$P2/sh_base.json" "$P2/sh_diff.log" --input prem-500x2500 > /dev/null 2>&1; rc2=$?
[ $rc1 -eq 0 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='PASS', d" "$P2/sh_c.json" && [ $rc2 -eq 1 ] \
    && ok "shaw final-state norms: exact rule -- identical PASS, a 15th-digit change FAIL" || bad "shaw norms rc=$rc1/$rc2"
# vlp4d sld10: file-sourced rows from outputs/nrj.out, exact; check_nrj.py structure
mkdir -p "$P2/vl/outputs"; python3 -c "
for i in range(41): print(f'{i*0.01:.13e} {-0.8-0.003*i:.13e} {(1e-15 if i%2 else -2e-16):.13e}')" > "$P2/vl/outputs/nrj.out"
printf 'Number of total iterations : 40\n' > "$P2/vl/stdout.log"
python3 - "$R" "$P2/vl" <<'PY' && ok "vlp4d sld10: e_norm_final / mass_final come from the captured nrj.out (last row), exact rules" || bad "vlp4d file-sourced quantities"
import sys, json; sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
from pathlib import Path
doc = hi.load(sys.argv[1] + "/level2/p3_vlp4d"); inp = hi.get_input(doc, "sld10")
q = hi.extract(doc, Path(sys.argv[2]) / "stdout.log", inp, run_dir=sys.argv[2])
assert abs(q["e_norm_final"]["value"] - (-0.8 - 0.003 * 40)) < 1e-12 and q["mass_final"]["value"] == -2e-16 and q["iterations"]["value"] == 40, q
r = hi.compare(doc, q, q, inp); assert r["verdict"] == "PASS" and not r["required_pending"], r
q2 = dict(q); q2["e_norm_final"] = dict(q["e_norm_final"], value=q["e_norm_final"]["value"] + 1e-12)
assert hi.compare(doc, q, q2, inp)["verdict"] == "FAIL"
q3 = hi.extract(doc, Path(sys.argv[2]) / "stdout.log", hi.get_input(doc, "sld10-large"), run_dir=sys.argv[2])
assert set(q3) == {"iterations"}, q3          # the large deck keeps its own quantities (the Landau fit is its check)
PY
python3 "$R/level2/p3_vlp4d/check_nrj.py" "$P2/vl/outputs/nrj.out" --lines 41 > "$P2/vl1.out" 2>&1; rc1=$?
head -40 "$P2/vl/outputs/nrj.out" > "$P2/vl_short.out"; python3 "$R/level2/p3_vlp4d/check_nrj.py" "$P2/vl_short.out" --lines 41 > /dev/null 2>&1; rc2=$?
sed '5s/.*/4.0000000000000e-02 -8.1e-01 1.0e-06/' "$P2/vl/outputs/nrj.out" > "$P2/vl_mass.out"; python3 "$R/level2/p3_vlp4d/check_nrj.py" "$P2/vl_mass.out" --lines 41 > /dev/null 2>&1; rc3=$?
[ $rc1 -eq 0 ] && grep -q "^PASS: vlp4d nrj check" "$P2/vl1.out" && [ $rc2 -eq 1 ] && [ $rc3 -eq 1 ] \
    && ok "vlp4d check_nrj.py: 41 finite rows PASS; 40 rows FAIL; a 1e-6 mass residual FAIL" || bad "check_nrj.py rc=$rc1/$rc2/$rc3"
# aobench image check
python3 -c "
import sys; w,h=4,3; sys.stdout.buffer.write(b'P6\n%d %d\n255\n' % (w,h) + bytes(range(w*h*3)))" > "$P2/ao.ppm"
sha="$(sha256sum "$P2/ao.ppm" | cut -d' ' -f1)"; echo "$sha  ao.ppm" > "$P2/ref.sha256"; echo "0000  ao.ppm" > "$P2/ref_wrong.sha256"
python3 "$R/level1/ao_bench/check_ppm.py" "$P2/ao.ppm" --reference "$P2/ref.sha256" > "$P2/ao1.out" 2>&1; rc1=$?
python3 "$R/level1/ao_bench/check_ppm.py" "$P2/ao.ppm" --reference "$P2/ref_wrong.sha256" > "$P2/ao2.out" 2>&1; rc2=$?
python3 "$R/level1/ao_bench/check_ppm.py" "$P2/ao.ppm" --reference "$P2/ref_missing.sha256" > "$P2/ao3.out" 2>&1; rc3=$?
[ $rc1 -eq 0 ] && grep -q "^PASS: aobench image check" "$P2/ao1.out" && [ $rc2 -eq 1 ] && grep -q "sha256 differs" "$P2/ao2.out" \
    && [ $rc3 -eq 1 ] && grep -q "no reference image hash" "$P2/ao3.out" \
    && ok "aobench check_ppm.py: byte-identical PASS; a different image FAIL; no captured reference FAIL (never PASS by default)" \
    || bad "check_ppm.py rc=$rc1/$rc2/$rc3"
python3 "$TOOL" check "$R/level1/ao_bench" w1664-h1664-iter1 --out "$P2/ao_dry" --dry-run 2>/dev/null | python3 -c "
import json, sys; d = json.load(sys.stdin)
assert d['outputs'][0]['glob'].endswith('/ao_dry/run/ao.ppm') and d['command'][-1].endswith('level1/ao_bench/reference/iter100.sha256'), d
" && ok "aobench check: ao.ppm of the run directory is captured and compared with the repository reference (dry run)" || bad "aobench check dry-run"
# quicksilver seed scatter statistics
qslog() {  # $1 file  $2 flux
printf '      99       150684        16384         3165            0        53241      1334462        66755       106691      1454458            0      2000      3000    %s    1.0    2.0    3.0\nPASS:: Absorption / Fission / Scatter Ratios maintained with 1%% tolerance\nPASS:: Collision to Facet Crossing Ratio maintained even balanced within 1%% tolerance\nPASS:: No Particles Lost During Run\nPASS:: Fluence is homogenous across cells with 6%% tolerance\n' "$2" > "$1"
}
for s in 11 22 33; do mkdir -p "$P2/qs/seed-$s"; echo "rc=0 seed=$s" > "$P2/qs/seed-$s/DONE"; done
qslog "$P2/qs/seed-11/stdout.log" 1.00e+02; qslog "$P2/qs/seed-22/stdout.log" 1.02e+02; qslog "$P2/qs/seed-33/stdout.log" 0.98e+02
python3 "$R/level2/quicksilver/seed_stats.py" "$P2/qs" --k 4 > "$P2/qs.out" 2>&1; rc=$?
[ $rc -eq 0 ] && grep -q "seed-varied runs used: 3" "$P2/qs.out" && grep -qE "scalar_flux +mean 100 +sigma 2 " "$P2/qs.out" && grep -q "tol 8.000e-02" "$P2/qs.out" \
    && ok "quicksilver seed_stats.py: mean / sigma of the final-cycle scalar flux over the seeds and the k-sigma near rule it implies (nothing written)" \
    || bad "seed_stats.py rc=$rc $(cat "$P2/qs.out" | tr '\n' '|')"
bash -n "$R/level2/quicksilver/seed_scatter.sh" && ok "quicksilver seed_scatter.sh: valid shell" || bad "seed_scatter.sh syntax"
for d in level2/branson level2/exampm level2/shaw level2/p3_vlp4d level1/ao_bench level2/quicksilver level2/examinimd level2/hipbone level2/miniweather level2/miniem; do
    python3 "$TOOL" validate "$R/$d" >/dev/null 2>&1 && ok "validate $d (second pass)" || bad "validate $d"
done

# --- CPU-reference checkers (2026-09-30): PASS on values equal to the reference, FAIL on a perturbation
P3="$TMP/refchk"; mkdir -p "$P3"
# hipBone: a synthetic log with the reference values of sweep-nx9-p14 (reference/<id>.json)
python3 - "$R/level2/hipbone/reference/sweep-nx9-p14.json" "$P3" <<'PY'
import json, sys
ref = json.load(open(sys.argv[1])); d = sys.argv[2]
def log(path, r0, r100, dofs=ref["dofs"], it=ref["cg_iterations"]):
    open(path, "w").write(f"== hipBone CUDA: mpirun ./hipBone -m CUDA -nx 9 -ny 9 -nz 9 -p 14 -v  (OMP_NUM_THREADS=4, input=sweep-nx9-p14)\n"
                          f"CG: initial res norm {r0:.15g}\nCG: it 100, r norm {r100:.12e}, alpha = 5.1e-01\nhipBone: 1, {dofs}, 1.0, {it}, 0.5\n")
log(f"{d}/hb_ok.log", ref["r_norm_initial"] * (1 + 5e-3), ref["r_norm_final"] * 1.05)      # within 1 % / |log10| 0.021
log(f"{d}/hb_bad_final.log", ref["r_norm_initial"], ref["r_norm_final"] * 1.5)                # |log10 1.5| = 0.176 > 0.1
log(f"{d}/hb_bad_dofs.log", ref["r_norm_initial"], ref["r_norm_final"], dofs=ref["dofs"] + 1)
log(f"{d}/hb_bad_init.log", ref["r_norm_initial"] * 1.02, ref["r_norm_final"])               # 2 % > 1 %
PY
python3 "$R/level2/hipbone/check_reference.py" --log "$P3/hb_ok.log" > "$P3/hb1.out" 2>&1; rc1=$?
python3 "$R/level2/hipbone/check_reference.py" --log "$P3/hb_bad_final.log" > "$P3/hb2.out" 2>&1; rc2=$?
python3 "$R/level2/hipbone/check_reference.py" --log "$P3/hb_bad_dofs.log" > "$P3/hb3.out" 2>&1; rc3=$?
python3 "$R/level2/hipbone/check_reference.py" --log "$P3/hb_bad_init.log" > "$P3/hb4.out" 2>&1; rc4=$?
[ $rc1 -eq 0 ] && grep -q "^PASS: hipBone reference check (sweep-nx9-p14)" "$P3/hb1.out" \
    && [ $rc2 -eq 1 ] && grep -q "|log10 ratio| 0.1761 > 0.1" "$P3/hb2.out" \
    && [ $rc3 -eq 1 ] && grep -q "dofs .* != reference" "$P3/hb3.out" \
    && [ $rc4 -eq 1 ] && grep -q "r_norm_initial .* > 0.01" "$P3/hb4.out" \
    && ok "hipbone check_reference.py: PASS within the rule; FAIL on a 1.5x final residual, a different dof count, a 2 % initial residual (negative tests)" \
    || bad "hipbone check_reference.py rc=$rc1/$rc2/$rc3/$rc4: $(tail -1 "$P3/hb2.out")"
for i in $(python3 -c "import yaml; print(' '.join(x['id'] for x in yaml.safe_load(open('$R/level2/hipbone/inputs.yaml'))['inputs']))"); do
    [ -f "$R/level2/hipbone/reference/$i.json" ] || { echo "   (hipbone reference/$i.json not yet written)"; }
done
# miniWeather: synthetic logs against reference/thermal-1024x512-1000s.json
python3 - "$R/level2/miniweather/reference/thermal-1024x512-1000s.json" "$P3" <<'PY'
import json, sys
ref = json.load(open(sys.argv[1])); d = sys.argv[2]
def log(path, dm, dte): open(path, "w").write(f"CPU Time: 1.0\nd_mass: {dm:e}\nd_te:   {dte:e}\n")
log(f"{d}/mw_ok.log", 1.5e-13, ref["d_te"] + 4e-8)      # within 1e-7
log(f"{d}/mw_bad_te.log", 0.0, ref["d_te"] + 2e-7)      # 2e-7 > 1e-7
log(f"{d}/mw_bad_mass.log", 5e-9, ref["d_te"])          # 5e-9 > 1e-9
PY
MWA=(--nx 1024 --nz 512 --sim-time 1000 --data-spec DATA_SPEC_THERMAL)
python3 "$R/level2/miniweather/check_reference.py" --log "$P3/mw_ok.log" "${MWA[@]}" > "$P3/mw1.out" 2>&1; rc1=$?
python3 "$R/level2/miniweather/check_reference.py" --log "$P3/mw_bad_te.log" "${MWA[@]}" > "$P3/mw2.out" 2>&1; rc2=$?
python3 "$R/level2/miniweather/check_reference.py" --log "$P3/mw_bad_mass.log" "${MWA[@]}" > "$P3/mw3.out" 2>&1; rc3=$?
python3 "$R/level2/miniweather/check_reference.py" --log "$P3/mw_ok.log" --nx 7 --nz 7 --sim-time 1 --data-spec DATA_SPEC_THERMAL > "$P3/mw4.out" 2>&1; rc4=$?
[ $rc1 -eq 0 ] && grep -q "^PASS: miniweather reference check (thermal-1024x512-1000s)" "$P3/mw1.out" \
    && [ $rc2 -eq 1 ] && grep -q "|diff| 2.00e-07 > 1e-07" "$P3/mw2.out" \
    && [ $rc3 -eq 1 ] && grep -q "|d_mass| = 5.000e-09 > 1e-09" "$P3/mw3.out" \
    && [ $rc4 -eq 1 ] && grep -q "no CPU reference for thermal-7x7-1s" "$P3/mw4.out" \
    && ok "miniweather check_reference.py: PASS within the rule; FAIL on d_te off by 2e-7, on d_mass 5e-9, on a grid without a reference (negative tests)" \
    || bad "miniweather check_reference.py rc=$rc1/$rc2/$rc3/$rc4: $(tail -1 "$P3/mw2.out")"
# ExaMiniMD SNAP: initial state and completeness
printf '#Timestep Temperature PotE ETot Time Atomsteps/s\n0 300.000000 0.000000 0.038172 0.000000 0.000000e+00\n50 332.570495 0.000000 0.042316 0.049562 6.440771e+04\n100 468.041359 0.000000 0.059554 0.097955 6.654094e+04\n' > "$P3/snap_ok.log"
sed 's/^0 300.000000/0 299.000000/' "$P3/snap_ok.log" > "$P3/snap_bad_t0.log"
head -3 "$P3/snap_ok.log" > "$P3/snap_short.log"
python3 "$R/level2/examinimd/validate_snap.py" --log "$P3/snap_ok.log" > "$P3/sn1.out" 2>&1; rc1=$?
python3 "$R/level2/examinimd/validate_snap.py" --log "$P3/snap_bad_t0.log" > "$P3/sn2.out" 2>&1; rc2=$?
python3 "$R/level2/examinimd/validate_snap.py" --log "$P3/snap_short.log" > "$P3/sn3.out" 2>&1; rc3=$?
[ $rc1 -eq 0 ] && grep -q "^ExaMiniMD SNAP check: PASS" "$P3/sn1.out" && grep -q "diagnostic: T(100) = 468.041359" "$P3/sn1.out" \
    && [ $rc2 -eq 1 ] && grep -q "T(0) = 299.0 differs" "$P3/sn2.out" \
    && [ $rc3 -eq 1 ] && grep -q "last thermo row is step 50" "$P3/sn3.out" \
    && ok "examinimd validate_snap.py: PASS on T(0) = 300 and a complete run; FAIL on T(0) = 299 and on an incomplete run; final T reported as diagnostic" \
    || bad "validate_snap.py rc=$rc1/$rc2/$rc3"
python3 "$TOOL" verdict level2/examinimd lj-40cubed-100 --measurement "$P3/no-such.json" >/dev/null 2>&1 || true
python3 -c "
import yaml, sys
d = yaml.safe_load(open('$R/level2/examinimd/inputs.yaml'))
roles = {q['name']: q.get('role', 'required') for q in d['baseline']['quantities']}
assert roles == {'final_step': 'required', 'temperature_final': 'diagnostic', 'pote_final': 'diagnostic'}, roles
assert 'acceptance criterion' in d['baseline']['method'] and 'DIAGNOSTIC' in d['baseline']['method']
" && ok "examinimd: final temperature / potential energy are diagnostics, the step count required; the method states the adopted criterion" \
   || bad "examinimd roles"


# ---- 17. Branson frozen references (2026-10-01): candidate validation reads reference/<id>.json, never reruns the CPU reference ----
P4="$TMP/bfrozen"; mkdir -p "$P4/cwd" "$P4/empty" "$P4/refs"
BR="$R/level2/branson"; BGPU="$FX/branson_lb_hohlraum_gpu.log"; BCPU="$FX/branson_lb_hohlraum_cpu_np24.log"; BDECK="$BR/inputs/3D_lb_hohlraum.xml"
# 17.1 the checker has no build / run path at all, and the replay of the saved lb-hohlraum GPU log passes in an empty cwd
! grep -q -E 'mpirun|cmake|subprocess' "$BR/check_reference.py" && ok "branson check_reference.py: no mpirun / cmake / subprocess -- the candidate check cannot start a CPU reference" || bad "branson check_reference.py contains a build or run path"
(cd "$P4/cwd" && python3 "$BR/check_reference.py" "$BGPU" --deck "$BDECK" > "$P4/replay.out" 2>&1); rc=$?
[ $rc -eq 0 ] && grep -q "^PASS: branson reference check (3D_lb_hohlraum.xml): GPU run vs the frozen CPU-only reference lb-hohlraum.json (24 rank(s)" "$P4/replay.out" \
    && grep -q "final-step photons transported: GPU 251243835  ref 251242903  rel diff 3.710e-06" "$P4/replay.out" \
    && grep -q "final Post mat E  : GPU 1.773700e-02  ref 1.773700e-02" "$P4/replay.out" \
    && grep -q "final completed step: 5 of 5" "$P4/replay.out" && [ -z "$(ls -A "$P4/cwd")" ] \
    && ok "branson frozen check: lb-hohlraum's saved GPU log vs reference/lb-hohlraum.json -> PASS on the final step (photons 251243835 vs 251242903), nothing written to the cwd" \
    || bad "branson frozen replay rc=$rc: $(tail -2 "$P4/replay.out" | tr '\n' '|')"
# 17.2 provenance is in the artifact and printed by the check
python3 - "$BR/reference/lb-hohlraum.json" "$BCPU" "$BDECK" <<'PY' && ok "branson reference/lb-hohlraum.json: schema, deck sha256 (= the committed deck), seed, upstream commit, CPU binary sha256, 24 ranks, launch, start/finish, CPU log sha256 (= the fixture log) and where it is kept, final-step quantities, rule + basis, generation date; the batch allocation (host, Slurm job) scrubbed and recorded as removed" || bad "branson reference provenance"
import hashlib, json, re, sys
d = json.load(open(sys.argv[1])); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
assert d["schema"] == "hpcperf-branson-reference-1" and d["benchmark"] == "branson" and d["input_id"] == "lb-hohlraum"
assert d["deck"] == "inputs/3D_lb_hohlraum.xml" and d["deck_sha256"] == sha(sys.argv[3]) and d["seed"] == 14706
assert re.fullmatch(r"[0-9a-f]{40}", d["upstream"]["commit"]) and d["upstream"]["repo"] == "lanl/branson"
r = d["reference_run"]; assert re.fullmatch(r"[0-9a-f]{64}", r["binary_sha256"]) and r["mpi_ranks"] == 24 and "USE_GPU=OFF" in r["build_options"]
assert r["launch"].startswith("taskset") and "mpirun -np 24" in r["launch"]
assert "allocation" not in r and "allocation" in r["scrubbed"]["removed"] and "Slurm job" not in json.dumps(d)  # scrub_provenance.py: machine identity gone, named in the record
assert r["started_utc"] == "2026-09-30T21:59:11Z" and r["finished_utc"] == "2026-10-01T00:54:59Z" and r["log_sha256"] == sha(sys.argv[2]) and "results directory" in r["log_kept_at"]
f = d["final_step"]; assert f["photons_transported"] == 251242903 and abs(f["post_mat_e"] - 1.7737e-02) < 1e-12 and f["t_e"] is None and d["steps"] == 5
assert d["per_step_photons_transported"][0] == 250694250 and d["per_step_photons_transported"][-1] == 251242903
assert d["tolerances"] == {"energy_rel": 0.05, "photons_rel": 0.05, "t_e_abs": 0.02} and "6 sigma" in d["tolerance_basis"] and d["rule"]["photons_transported"].startswith("rel <= 0.05 (final step")
assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", d["generated_utc"]) and "generate_reference.sh" in d["generated_by"]
PY
grep -q "== frozen reference reference/lb-hohlraum.json: CPU-only Branson (USE_GPU=OFF), 24 MPI rank(s), binary sha256 392c0d0c32a0..., CPU log sha256 95b075a1f431... (run finished 2026-10-01T00:54:59Z)" "$P4/replay.out" \
    && ok "branson frozen check prints the reference provenance (ranks, binary and log sha256, finish time, deck sha256 verified)" || bad "branson provenance line missing: $(head -1 "$P4/replay.out")"
# 17.3 every registered deck has a frozen reference whose deck sha256 is the committed deck's; freeze is reproducible from the fixture log
python3 - "$R" "$BCPU" "$P4" <<'PY' && ok "branson: all four registered inputs have reference/<id>.json bound to the committed deck by sha256; freeze of the fixture CPU log reproduces lb-hohlraum.json's values" || bad "branson references incomplete or freeze not reproducible"
import hashlib, json, os, subprocess, sys, yaml
R, cpu, tmp = sys.argv[1:4]; br = f"{R}/level2/branson"
ids = [i["id"] for i in yaml.safe_load(open(f"{br}/inputs.yaml"))["inputs"]]
assert sorted(ids) == sorted(os.path.splitext(f)[0] for f in os.listdir(f"{br}/reference") if f.endswith(".json")), ids
for i in yaml.safe_load(open(f"{br}/inputs.yaml"))["inputs"]:
    d = json.load(open(f"{br}/reference/{i['id']}.json")); deck = i["params"]["deck"]
    assert d["deck"] == deck and d["deck_sha256"] == hashlib.sha256(open(f"{br}/{deck}", "rb").read()).hexdigest(), i["id"]
    assert d["reference_run"]["mpi_ranks"] == (24 if i["id"] == "lb-hohlraum" else 1)
out = f"{tmp}/refreeze.json"
subprocess.run(["python3", f"{br}/check_log.py", "freeze", "--input-id", "lb-hohlraum", "--deck", f"{br}/inputs/3D_lb_hohlraum.xml", "--cpu-log", cpu, "--ranks", "24", "--out", out, "--generated-utc", "2026-10-01T00:00:00Z"], check=True, capture_output=True)
a, b = json.load(open(out)), json.load(open(f"{br}/reference/lb-hohlraum.json"))
for k in ("final_step", "per_step_photons_transported", "steps", "deck_sha256", "seed", "tolerances", "rule"):
    assert a[k] == b[k], k
assert a["reference_run"]["log_sha256"] == b["reference_run"]["log_sha256"]
PY
# 17.4 negative: a missing reference is an explicit error and nothing is generated
(cd "$P4/cwd" && python3 "$BR/check_reference.py" "$BGPU" --deck "$BDECK" --reference-dir "$P4/empty" > "$P4/missing.out" 2>&1); rc=$?
[ $rc -eq 2 ] && grep -q "^FAIL: branson reference check -- ERROR: no frozen reference for deck 3D_lb_hohlraum.xml" "$P4/missing.out" && grep -q "never done by this check" "$P4/missing.out" \
    && [ -z "$(ls -A "$P4/empty")" ] && [ -z "$(ls -A "$P4/cwd")" ] \
    && ok "neg: missing frozen reference -> exit 2 + explicit FAIL/ERROR line, no reference generated, nothing written" || bad "neg: missing reference rc=$rc $(tail -1 "$P4/missing.out")"
# 17.5 negative: a deck whose content differs from the reference's sha256 is refused
cp "$BDECK" "$P4/3D_lb_hohlraum.xml"; printf '<!-- edited -->\n' >> "$P4/3D_lb_hohlraum.xml"
python3 "$BR/check_reference.py" "$BGPU" --deck "$P4/3D_lb_hohlraum.xml" > "$P4/deck.out" 2>&1; rc=$?
[ $rc -eq 2 ] && grep -q "deck sha256 mismatch" "$P4/deck.out" && grep -q "^FAIL: branson reference check -- ERROR" "$P4/deck.out" \
    && ok "neg: deck content differs from the reference's deck sha256 -> refused (exit 2)" || bad "neg: deck mismatch rc=$rc $(tail -1 "$P4/deck.out")"
# 17.6 negative: corrupted references are refused (truncated JSON, a missing final_step field, altered tolerances, another schema)
cp "$BR/reference/lb-hohlraum.json" "$P4/refs/lb-hohlraum.json"; head -c 200 "$BR/reference/lb-hohlraum.json" > "$P4/refs_trunc.json"; mkdir -p "$P4/trunc"; mv "$P4/refs_trunc.json" "$P4/trunc/lb-hohlraum.json"
python3 "$BR/check_reference.py" "$BGPU" --deck "$BDECK" --reference-dir "$P4/trunc" > "$P4/c1.out" 2>&1; rc1=$?
python3 - "$P4" <<'PY'
import json, os, sys
d = json.load(open(f"{sys.argv[1]}/refs/lb-hohlraum.json"))
for name, mut in (("nofield", lambda x: x["final_step"].pop("photons_transported")), ("tol", lambda x: x["tolerances"].update(energy_rel=0.5)),
                  ("schema", lambda x: x.update(schema="hpcperf-branson-reference-9")), ("nolog", lambda x: x["reference_run"].pop("log_sha256"))):
    x = json.loads(json.dumps(d)); mut(x); os.makedirs(f"{sys.argv[1]}/{name}", exist_ok=True)
    json.dump(x, open(f"{sys.argv[1]}/{name}/lb-hohlraum.json", "w"))
PY
python3 "$BR/check_reference.py" "$BGPU" --deck "$BDECK" --reference-dir "$P4/nofield" > "$P4/c2.out" 2>&1; rc2=$?
python3 "$BR/check_reference.py" "$BGPU" --deck "$BDECK" --reference-dir "$P4/tol" > "$P4/c3.out" 2>&1; rc3=$?
python3 "$BR/check_reference.py" "$BGPU" --deck "$BDECK" --reference-dir "$P4/schema" > "$P4/c4.out" 2>&1; rc4=$?
python3 "$BR/check_reference.py" "$BGPU" --deck "$BDECK" --reference-dir "$P4/nolog" > "$P4/c5.out" 2>&1; rc5=$?
[ $rc1 -eq 2 ] && grep -q "unreadable reference file" "$P4/c1.out" && [ $rc2 -eq 2 ] && grep -q "final_step.photons_transported missing" "$P4/c2.out" \
    && [ $rc3 -eq 2 ] && grep -q "differ from the checker's rule" "$P4/c3.out" && [ $rc4 -eq 2 ] && grep -q "schema" "$P4/c4.out" \
    && [ $rc5 -eq 2 ] && grep -q "reference_run.log_sha256 missing" "$P4/c5.out" \
    && ok "neg: truncated JSON, a missing final quantity, altered tolerances, another schema, missing log provenance -> each refused (exit 2), never repaired" \
    || bad "neg: corrupted references rc=$rc1/$rc2/$rc3/$rc4/$rc5: $(tail -1 "$P4/c1.out" "$P4/c2.out" "$P4/c3.out" "$P4/c4.out" "$P4/c5.out" | tr '\n' '|')"
# 17.7 negative: the FINAL step's photon count / energy is what is compared -- breaking the last line fails even with the first intact
python3 - "$BGPU" "$P4" <<'PY'
import re, sys
t = open(sys.argv[1]).read(); d = sys.argv[2]
lines = t.splitlines(True)
idx = [i for i, l in enumerate(lines) if "Total Photons transported:" in l]; assert len(idx) == 5
last = lines[idx[-1]]; n = int(re.search(r"(\d+)", last).group(1))
bad_last = lines[:]; bad_last[idx[-1]] = last.replace(str(n), str(int(n * 1.1))); open(f"{d}/gpu_bad_last_photons.log", "w").write("".join(bad_last))
first = lines[idx[0]]; n0 = int(re.search(r"(\d+)", first).group(1))
bad_first = lines[:]; bad_first[idx[0]] = first.replace(str(n0), str(int(n0 * 1.1))); open(f"{d}/gpu_bad_first_photons.log", "w").write("".join(bad_first))
pm = [i for i, l in enumerate(lines) if "Post mat E:" in l]; assert len(pm) == 5
lp = lines[pm[-1]]; v = re.search(r"Post mat E: ([0-9.eE+-]+)", lp).group(1)
bad_e = lines[:]; bad_e[pm[-1]] = lp.replace(v, f"{float(v) * 1.1:.6e}"); open(f"{d}/gpu_bad_final_energy.log", "w").write("".join(bad_e))
PY
python3 "$BR/check_reference.py" "$P4/gpu_bad_last_photons.log" --deck "$BDECK" > "$P4/n1.out" 2>&1; rc1=$?
python3 "$BR/check_reference.py" "$P4/gpu_bad_first_photons.log" --deck "$BDECK" > "$P4/n2.out" 2>&1; rc2=$?
python3 "$BR/check_reference.py" "$P4/gpu_bad_final_energy.log" --deck "$BDECK" > "$P4/n3.out" 2>&1; rc3=$?
[ $rc1 -eq 1 ] && grep -q "final-step transported photon count differs by 1.000e-01" "$P4/n1.out" && grep -q "^FAIL: branson reference check (3D_lb_hohlraum.xml)" "$P4/n1.out" \
    && [ $rc2 -eq 0 ] && grep -q "^PASS: branson reference check" "$P4/n2.out" \
    && [ $rc3 -eq 1 ] && grep -q "Post mat E differs by 1.000e-01" "$P4/n3.out" \
    && ok "neg: final-step photon count +10 % -> FAIL (first step intact); only the first step's count altered -> still PASS (the final step is the compared value); final Post mat E +10 % -> FAIL" \
    || bad "neg: final-step rules rc=$rc1/$rc2/$rc3: $(tail -1 "$P4/n1.out" "$P4/n2.out" "$P4/n3.out" | tr '\n' '|')"
# 17.8 check_log.py cmp on the two saved logs uses the final step too: the last CPU count broken -> FAIL even though the first is identical
python3 "$BR/check_log.py" cmp "$BGPU" "$BCPU" > "$P4/cmp1.out" 2>&1; rc1=$?
python3 - "$BCPU" "$P4" <<'PY'
import re, sys
lines = open(sys.argv[1]).read().splitlines(True); idx = [i for i, l in enumerate(lines) if "Total Photons transported:" in l]
n = int(re.search(r"(\d+)", lines[idx[-1]]).group(1)); lines[idx[-1]] = lines[idx[-1]].replace(str(n), str(int(n * 0.9)))
open(f"{sys.argv[2]}/cpu_bad_last.log", "w").write("".join(lines))
PY
python3 "$BR/check_log.py" cmp "$BGPU" "$P4/cpu_bad_last.log" > "$P4/cmp2.out" 2>&1; rc2=$?
[ $rc1 -eq 0 ] && grep -q "final-step photons transported: GPU 251243835  CPU 251242903" "$P4/cmp1.out" \
    && [ $rc2 -eq 1 ] && grep -q "final-step transported photon count differs by 1.111e-01" "$P4/cmp2.out" \
    && ok "branson check_log.py cmp (saved lb-hohlraum logs): compares the final step's photon count (251243835 vs 251242903); the last CPU count -10 % -> FAIL although the first count is identical" \
    || bad "branson cmp first-vs-last rc=$rc1/$rc2: $(tail -1 "$P4/cmp1.out" "$P4/cmp2.out" | tr '\n' '|')"
# 17.9 freeze refuses a GPU log and an unfinished run; generate_reference.sh refuses an unregistered input and an existing reference
python3 "$BR/check_log.py" freeze --input-id x --deck "$BDECK" --cpu-log "$BGPU" --ranks 1 --out "$P4/x.json" > "$P4/f1.out" 2>&1; rc1=$?
head -60 "$BCPU" > "$P4/cpu_unfinished.log"
python3 "$BR/check_log.py" freeze --input-id x --deck "$BDECK" --cpu-log "$P4/cpu_unfinished.log" --ranks 1 --out "$P4/x.json" > "$P4/f2.out" 2>&1; rc2=$?
bash "$BR/generate_reference.sh" no-such-input --from-cpu-log "$BCPU" --ranks 1 --binary-sha256 0 > "$P4/g1.out" 2>&1; rc3=$?
bash "$BR/generate_reference.sh" lb-hohlraum --from-cpu-log "$BCPU" --ranks 24 --binary-sha256 0 > "$P4/g2.out" 2>&1; rc4=$?
[ $rc1 -ne 0 ] && grep -q "a reference must come from the CPU-only build" "$P4/f1.out" && [ $rc2 -ne 0 ] && grep -q "did not finish" "$P4/f2.out" && [ ! -f "$P4/x.json" ] \
    && [ $rc3 -eq 2 ] && grep -q "not registered" "$P4/g1.out" && [ $rc4 -eq 2 ] && grep -q "exists" "$P4/g2.out" \
    && ok "neg: freeze refuses a GPU log and an unfinished CPU run; generate_reference.sh refuses an unregistered input and never overwrites a frozen reference without --force" \
    || bad "neg: freeze / generate guards rc=$rc1/$rc2/$rc3/$rc4"


# ---- 18. Level 3 timing metadata (2026-10-02): kind app_timer and status NO_TIMED_REGION, reconciled with tools/timing/apptimers.py ----
for d in level3/cp2k level3/dftfe level3/exaca level3/lammps level3/nekrs level3/nyx level3/qmcpack level3/sparta level3/specfem3d level3/warpx; do
    python3 "$TOOL" validate "$R/$d" >/dev/null 2>&1 || bad "validate $d: $(python3 "$TOOL" validate "$R/$d" 2>&1 | noise | head -2)"
done; ok "every Level 3 registry validates with the reconciled timing blocks"
python3 - "$R" "$TMP" <<'PY' && ok "schema: kind app_timer needs app_timer {source: tools/timing/apptimers.py:<app>, region}; kind none accepts NEEDS_TIMING_SUPPORT | NO_TIMED_REGION with a reason, nothing else" || bad "schema: Level 3 timing kinds"
import copy, os, sys, yaml
sys.path.insert(0, sys.argv[1] + "/tools/inputs"); import hpcperf_inputs as hi
base = yaml.safe_load(open(sys.argv[1] + "/level3/exaca/inputs.yaml"))
def errs(timing, inp_timing=None):
    d = copy.deepcopy(base); d["timing"] = timing
    if inp_timing is not None:
        d["inputs"][0]["timing"] = inp_timing
    p = os.path.join(sys.argv[2], "l3t"); os.makedirs(p, exist_ok=True)
    yaml.safe_dump(d, open(os.path.join(p, "inputs.yaml"), "w"))
    return hi.validate(hi.load(p))
assert errs({"kind": "app_timer", "unit": "s", "scope": "x", "app_timer": {"source": "tools/timing/apptimers.py:exaca", "region": "r"}}) == []
assert any("kind app_timer requires app_timer" in e for e in errs({"kind": "app_timer", "unit": "s", "scope": "x"}))
assert any("app_timer must be" in e for e in errs({"kind": "app_timer", "unit": "s", "scope": "x", "app_timer": {"source": "elsewhere.py:exaca", "region": "r"}}))
assert any("unit must be" in e for e in errs({"kind": "app_timer", "unit": "parsec", "scope": "x", "app_timer": {"source": "tools/timing/apptimers.py:exaca", "region": "r"}}))
assert errs({"kind": "none", "status": "NO_TIMED_REGION", "reason": "no loop"}) == []
assert errs({"kind": "none", "status": "NEEDS_TIMING_SUPPORT", "reason": "no timer"}) == []
assert any("NEEDS_TIMING_SUPPORT | NO_TIMED_REGION" in e for e in errs({"kind": "none", "status": "BOGUS", "reason": "x"}))
assert any("NEEDS_TIMING_SUPPORT | NO_TIMED_REGION" in e for e in errs({"kind": "none", "status": "NO_TIMED_REGION"}))
assert errs(base["timing"], {"kind": "none", "status": "NO_TIMED_REGION", "reason": "this input has no loop"}) == []
assert any("app_timer must be" in e for e in errs(dict(base["timing"], app_timer={"source": "tools/timing/apptimers.py:exaca"})))
PY
out="$(python3 "$TOOL" parse-timing "$R/level3/cp2k" /dev/null 2>&1 | noise)"
case "$out" in *"APP_TIMER: the headline timer of this input is read by tools/timing"*apptimers.py:cp2k*) ok "parse-timing cp2k: APP_TIMER (read by tools/timing/apptimers.py, not a stdout line)" ;;
               *) bad "parse-timing cp2k: $out" ;; esac
out="$(python3 "$TOOL" parse-timing "$R/level3/cp2k" /dev/null --input regtest-gpw-h2o-geoopt 2>&1 | noise)"
case "$out" in *"NO_TIMED_REGION:"*"geometry optimisation"*) ok "parse-timing cp2k regtest: NO_TIMED_REGION (no MD loop in this input)" ;;
               *) bad "parse-timing cp2k regtest: $out" ;; esac
out="$(python3 "$TOOL" parse-timing "$R/level3/dftfe" /dev/null --input llzo-192atoms 2>&1 | noise)"
case "$out" in *"NO_TIMED_REGION:"*"ground-state"*) ok "parse-timing dftfe llzo: NO_TIMED_REGION (ground state, no MD steps)" ;;
               *) bad "parse-timing dftfe llzo: $out" ;; esac
python3 - "$R" <<'PY' && ok "every Level 3 registry documents the headline timer (app_timer.source = tools/timing/apptimers.py:<app>) and names the timer definition of that application" || bad "Level 3 app_timer documentation"
import glob, os, sys, yaml
sys.path.insert(0, sys.argv[1] + "/tools/timing"); import apptimers
for f in sorted(glob.glob(sys.argv[1] + "/level3/*/inputs.yaml")):
    d = yaml.safe_load(open(f)); app = d["benchmark"]
    assert d["timing"].get("app_timer", {}).get("source") == f"tools/timing/apptimers.py:{app}", f
    assert app in apptimers.TIMERS and d["timing"]["app_timer"].get("region"), f
    assert d["timing"]["kind"] != "none", f                      # no Level 3 registry is NEEDS_TIMING_SUPPORT any more
PY

# ---- 19. a stored measurement's comparison verdict is re-judged under the CURRENT registry roles/rules (2026-10-02) ----
# fakediag (group 10.3): energy (required, rel) + pass_marker (required, present) + iterations (diagnostic, record)
mkmeas() {   # mkmeas <out.json> <stored verdict> <checks json array>
    python3 - "$1" "$2" "$3" <<'PY'
import json, sys
json.dump({"schema": "hpcperf-measurement-1", "benchmark": "fakediag", "level": 1, "input_id": "a",
           "summary": {"baseline_verdict": sys.argv[2], "needs_validation": [], "baseline_checks": [{"verdict": sys.argv[2], "checks": json.loads(sys.argv[3])}]}},
          open(sys.argv[1], "w"))
PY
}
mkdir -p "$TMP/rj"
mkmeas "$TMP/rj/same.json" PASS '[{"name":"energy","rule":"rel","role":"required","ok":true},{"name":"pass_marker","rule":"present","role":"required","ok":true},{"name":"iterations","rule":"record","role":"diagnostic","ok":true}]'
python3 "$TOOL" verdict "$FR/level1/fakediag" a --measurement "$TMP/rj/same.json" > "$TMP/rj/same.out" 2>/dev/null; rc=$?
[ $rc -eq 0 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='PASS' and d['compare_verdict']=='PASS' and 'compare_rejudged' not in d, d" "$TMP/rj/same.out" \
    && ok "re-judge: a stored PASS whose checks are the registry's current required rules stands (PASS, no note)" || bad "re-judge same: rc=$rc $(cat "$TMP/rj/same.out")"
# the stored PASS rested on a quantity that is diagnostic now (the nekRS ci_failed case): it verifies nothing -> INCOMPLETE, never PASS
mkmeas "$TMP/rj/diag.json" PASS '[{"name":"iterations","rule":"record","role":"required","ok":true},{"name":"gone_marker","rule":"absent","role":"required","present":false,"ok":true}]'
python3 "$TOOL" verdict "$FR/level1/fakediag" a --measurement "$TMP/rj/diag.json" > "$TMP/rj/diag.out" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='INCOMPLETE' and d['compare_verdict']=='NONE' and 'no currently required quantity was verified' in d['compare_rejudged'] and d['required_pending']==['energy','pass_marker'], d" "$TMP/rj/diag.out" \
    && ok "re-judge: a stored PASS resting on quantities that are diagnostic / absent from the registry now -> compare NONE, verdict INCOMPLETE with the note and the pending required quantities" || bad "re-judge diag: rc=$rc $(cat "$TMP/rj/diag.out")"
# a required quantity verified then under ANOTHER rule than today's is pending now
mkmeas "$TMP/rj/rule.json" PASS '[{"name":"energy","rule":"abs","role":"required","ok":true},{"name":"pass_marker","rule":"present","role":"required","ok":true}]'
python3 "$TOOL" verdict "$FR/level1/fakediag" a --measurement "$TMP/rj/rule.json" > "$TMP/rj/rule.out" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='INCOMPLETE' and d['compare_verdict']=='INCOMPLETE' and d['required_pending']==['energy'] and 'pending now: energy' in d['compare_rejudged'], d" "$TMP/rj/rule.out" \
    && ok "re-judge: a quantity verified under a rule the registry no longer uses is pending (INCOMPLETE, pending now: energy)" || bad "re-judge rule: rc=$rc $(cat "$TMP/rj/rule.out")"
# a currently required quantity that FAILED then -> FAIL even if the stored verdict was INCOMPLETE
mkmeas "$TMP/rj/fail.json" INCOMPLETE '[{"name":"energy","rule":"rel","role":"required","ok":false}]'
python3 "$TOOL" verdict "$FR/level1/fakediag" a --measurement "$TMP/rj/fail.json" > "$TMP/rj/fail.out" 2>/dev/null; rc=$?
[ $rc -eq 1 ] && grep -q '"verdict": "FAIL"' "$TMP/rj/fail.out" && ok "re-judge: a currently required quantity that failed then -> FAIL (nothing outweighs a failure)" || bad "re-judge fail: rc=$rc $(cat "$TMP/rj/fail.out")"
# a stored INCOMPLETE that verified nothing stays as stored (no note): only a change of substance is reported
mkmeas "$TMP/rj/inc.json" INCOMPLETE '[{"name":"iterations","rule":"record","role":"diagnostic","ok":true}]'
python3 "$TOOL" verdict "$FR/level1/fakediag" a --measurement "$TMP/rj/inc.json" > "$TMP/rj/inc.out" 2>/dev/null; rc=$?
[ $rc -eq 3 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='INCOMPLETE' and d['compare_verdict']=='INCOMPLETE' and 'compare_rejudged' not in d, d" "$TMP/rj/inc.out" \
    && ok "re-judge: a stored INCOMPLETE that verified nothing is kept as stored (no note)" || bad "re-judge inc: rc=$rc $(cat "$TMP/rj/inc.out")"
# a stored PASS with a passing check that covers everything: the check carries the verdict (PASS), the comparison note stays
cat > "$TMP/rj/check.json" <<EOF
{"schema": "$(python3 -c "import sys; sys.path.insert(0,'$R/tools/inputs'); import hpcperf_inputs as h; print(h.CHECK_SCHEMA)")", "benchmark": "fakediag", "input_id": "a", "verdict": "PASS", "covers": "all",
 "workload": $(python3 "$TOOL" identity "$FR/level1/fakediag" a 2>/dev/null | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)['workload']))")}
EOF
python3 "$TOOL" verdict "$FR/level1/fakediag" a --measurement "$TMP/rj/diag.json" --check "$TMP/rj/check.json" > "$TMP/rj/chk.out" 2>/dev/null; rc=$?
[ $rc -eq 0 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='PASS' and d['compare_verdict']=='NONE' and 'covers every pending' in d['reason'], d" "$TMP/rj/chk.out" \
    && ok "re-judge: with a passing check covering all, the input is PASS on the check (the vacuous comparison counts for nothing)" || bad "re-judge chk: rc=$rc $(cat "$TMP/rj/chk.out")"
# an older measurement file (schema measurement-1: run_ok, no comparison_rules / baseline_verdict) is re-summarised and its
# comparison re-derived from the stored runs against the working baseline under the current registry (the audit did this
# already; `verdict` must agree with it)
python3 - "$TMP/rj/old.json" "$TMP/diag_baseline.json" <<'PY'
import json, sys
json.dump({"schema": "hpcperf-measurement-1", "benchmark": "fakediag", "level": 1, "input_id": "a", "measured_runs": 2,
           "summary": {"run_ok": True, "timing_ok": True, "baseline_file": sys.argv[2]},
           "runs": [{"label": "rep1", "measured": True, "exit_code": 0, "e2e_s": 1.5, "main_compute_s": 1.5, "timing": {"value": 1.5},
                     "baseline_quantities": {"energy": {"value": 42.000000}, "pass_marker": {"present": True, "count": 1}, "iterations": {"value": 17}}},
                    {"label": "rep2", "measured": True, "exit_code": 0, "e2e_s": 1.4, "main_compute_s": 1.4, "timing": {"value": 1.4},
                     "baseline_quantities": {"energy": {"value": 42.000010}, "pass_marker": {"present": True, "count": 1}, "iterations": {"value": 19}}}]},
          open(sys.argv[1], "w"))
PY
python3 "$TOOL" verdict "$FR/level1/fakediag" a --measurement "$TMP/rj/old.json" > "$TMP/rj/old.out" 2>"$TMP/rj/old.err"; rc=$?
[ $rc -eq 0 ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['verdict']=='PASS' and d['compare_verdict']=='PASS' and 're-derived' in d.get('compare_rejudged',''), d" "$TMP/rj/old.out" \
    && ok "re-judge: an older measurement file without a stored verdict is re-derived against its baseline under the current registry (PASS, noted)" || bad "re-judge old: rc=$rc $(cat "$TMP/rj/old.out" "$TMP/rj/old.err" | head -c 600)"

# ---- 20. Level 3 checkers added 2026-10-06 (synthetic evidence; no GPU) ----
mkdir -p "$TMP/wx"
python3 - "$TMP/wx" <<'PY'
import sys
d = sys.argv[1]
def w(name, rows): open(f"{d}/{name}", "w").write("# step time ...\n" + "".join(" ".join(str(x) for x in r) + "\n" for r in rows))
w("NP.txt", [[s, s * 1e-15, 131072, 131072, 6.4e11] for s in range(0, 21)])
w("EP.txt", [[s, 0, 1.0] for s in range(0, 21)]); w("EF.txt", [[s, 0, 0.5] for s in range(0, 21)])
PY
out="$(python3 "$R/level3/warpx/check_particle_conservation.py" "$TMP/wx" 20 2>&1)"; rc=$?
[ $rc -eq 0 ] && echo "$out" | grep -q '^PASS: WarpX uniform_plasma particle conservation' && ok "warpx checker: constant count and weight to the registered final step -> PASS" || bad "warpx checker pass: $out"
out="$(python3 "$R/level3/warpx/check_particle_conservation.py" "$TMP/wx" 100 2>&1)"; rc=$?
[ $rc -ne 0 ] && echo "$out" | grep -q 'registered final step 100' && ok "warpx checker: a run that stops before the registered final step -> FAIL" || bad "warpx checker steps: $out"
sed -i '12s/131072 131072/131071 131072/' "$TMP/wx/NP.txt"
out="$(python3 "$R/level3/warpx/check_particle_conservation.py" "$TMP/wx" 20 2>&1)"; rc=$?
[ $rc -ne 0 ] && echo "$out" | grep -q 'not conserved' && ok "warpx checker: one lost macroparticle -> FAIL" || bad "warpx checker loss: $out"
mkdir -p "$TMP/sf/ref" "$TMP/sf/run"
python3 - "$TMP/sf" <<'PY'
import math, sys
d = sys.argv[1]
f = lambda t: math.exp(-((t - 5.0) / 2.0) ** 2) * math.sin(2 * t)
for st in ("X1", "X2"):
    open(f"{d}/ref/DB.{st}.BXZ.semd", "w").writelines(f"{-10 + 0.05 * i:.6f} {f(-10 + 0.05 * i):.9e}\n" for i in range(800))
    open(f"{d}/run/DB.{st}.BXZ.semd", "w").writelines(f"{-10 + 0.025 * i:.6f} {f(-10 + 0.025 * i):.9e}\n" for i in range(1000))
open(f"{d}/cmp.py", "w").write(
"import sys, glob, os\n"
"syn, ref = sys.argv[1], sys.argv[2]\n"
"fs = sorted(glob.glob(ref + '*.semd'))\n"
"bad = 0\n"
"for r in fs:\n"
"    a = [float(l.split()[1]) for l in open(r)]; b = [float(l.split()[1]) for l in open(syn + os.path.basename(r))]\n"
"    if len(a) != len(b) or max(abs(x - y) for x, y in zip(a, b)) > 1e-6: bad += 1\n"
"print(f'{len(fs)} seismograms compared')\n"
"print('no poor correlations found' if not bad else 'poor correlation')\n"
"print('no poor matches found' if not bad else 'poor match')\n"
"print('no significant time shifts found')\n")
PY
out="$(python3 "$R/level3/specfem3d/check_refined_vs_ref_seis.py" "$TMP/sf/run" "$TMP/sf/ref" "$TMP/sf/cmp.py" "$TMP/sf/w1" 2>&1)"; rc=$?
[ $rc -eq 0 ] && echo "$out" | grep -q 'window -10..14.95 s' && ok "specfem3d checker: a DT/2 run is decimated onto the reference grid and compared over the common window -> PASS" || bad "specfem3d checker pass: $out"
python3 - "$TMP/sf" <<'PY'
import sys
d = sys.argv[1]
L = open(f"{d}/run/DB.X1.BXZ.semd").read().split("\n")
open(f"{d}/run/DB.X1.BXZ.semd", "w").write("\n".join(f"{float(x.split()[0]) + 0.0125:.6f} {x.split()[1]}" if x.strip() else x for x in L))
PY
out="$(python3 "$R/level3/specfem3d/check_refined_vs_ref_seis.py" "$TMP/sf/run" "$TMP/sf/ref" "$TMP/sf/cmp.py" "$TMP/sf/w2" 2>&1)"; rc=$?
[ $rc -ne 0 ] && echo "$out" | grep -q 'VALIDATION ERROR' && ok "specfem3d checker: a trace off the reference time grid -> FAIL (never compared by index)" || bad "specfem3d checker grid: $out"
python3 - "$R" <<'PY' && ok "Level 3 registries: the six checks of 2026-10-06 are executable (post_run / standalone), nekRS records the exact-solution L2 errors as diagnostics" || bad "Level 3 2026-10-06 check blocks"
import sys, yaml
R = sys.argv[1]
want = {("warpx", "uniform-plasma-128cubed-20"): "post_run", ("warpx", "uniform-plasma-256cubed-20"): "post_run", ("warpx", "uniform-plasma-64x32x32-100"): "post_run",
        ("specfem3d", "homogeneous-halfspace-refine2-1000"): "post_run", ("specfem3d", "homogeneous-halfspace-refine2-5000"): "post_run", ("nyx", "lya-adiabatic-64cubed"): "standalone"}
for (a, i), k in want.items():
    d = yaml.safe_load(open(f"{R}/level3/{a}/inputs.yaml"))
    assert next(x for x in d["inputs"] if x["id"] == i)["check"]["kind"] == k, (a, i)
d = yaml.safe_load(open(f"{R}/level3/nekrs/inputs.yaml"))
q = {x["name"]: x for x in d["baseline"]["quantities"]}
assert all(q[f"l2err_{n}_final"]["role"] == "diagnostic" for n in ("u", "p", "s00", "s01"))
assert all("DOES print the exact-solution error" in x["check"]["reason"] for x in d["inputs"])
PY

# ---- correctness-probe inputs: checked, never measured, never the default, no coverage count -------------------
mkdir -p "$TMP/probe"
cat > "$TMP/probe/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: probe
level: 1
default_input: perf-a
entry: {kind: binary, path: build/probe/cuda/probe_cuda}
timing: {scope: x, kind: total, unit: ms, regex: 'time (?P<value>\d+)', select: only}
baseline: {quantities: [{name: q, regex: 'q=(?P<value>\d+)', compare: {rule: exact}}]}
coverage: {status: SINGLE_INPUT, reason: one performance input}
inputs:
  - {id: perf-a, case: c, variant: size, source: {kind: custom, derivation: d}, params: {}, args: ['1'], backends_validated: []}
  - {id: probe-b, purpose: correctness-probe, probe_basis: 'random data: a constant fill cannot pass', case: c, variant: parameter, source: {kind: custom, derivation: d}, params: {}, args: ['--probe'], backends_validated: []}
EOF
out="$(python3 "$TOOL" validate "$TMP/probe" 2>&1 | noise)"; rc=$?
[ $rc -eq 0 ] && ok "probe: a registry with one performance input + one correctness probe is SINGLE_INPUT (the probe does not count)" || bad "probe validate: $out"
python3 "$TOOL" list "$TMP/probe" 2>/dev/null | grep -q '^probe-b .*(correctness-probe)' && ok "probe: list marks the probe" || bad "probe list"
python3 "$TOOL" measure "$TMP/probe" probe-b --out "$TMP/probe/m" >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -eq 1 ] && grep -q 'correctness-probe input: it is checked' "$TMP/e" && [ ! -e "$TMP/probe/m" ] && ok "probe: measure refuses a correctness probe (exit 1, nothing run)" || bad "probe measure: rc=$rc $(cat "$TMP/e")"
python3 "$TOOL" check "$TMP/probe" probe-b --out "$TMP/probe/c" --dry-run >/dev/null 2>"$TMP/e"; rc=$?
[ $rc -ne 1 ] || ! grep -q 'correctness-probe' "$TMP/e" && ok "probe: check is not refused for a correctness probe" || bad "probe check refused: $(cat "$TMP/e")"
sed -e 's/^default_input: perf-a/default_input: probe-b/' "$TMP/probe/inputs.yaml" > "$TMP/probe/x" && mkdir -p "$TMP/probe2" && mv "$TMP/probe/x" "$TMP/probe2/inputs.yaml"
out="$(python3 "$TOOL" validate "$TMP/probe2" 2>&1 | noise)"; rc=$?
[ $rc -eq 1 ] && grep -q 'cannot be the default_input' <<<"$out" && ok "probe: a correctness probe as default_input is refused" || bad "probe default: $out"
sed -e "s/probe_basis: 'random data: a constant fill cannot pass', //" -e 's/^coverage: .*/coverage: {status: MULTI_INPUT}/' "$TMP/probe/inputs.yaml" > "$TMP/probe2/inputs.yaml"
out="$(python3 "$TOOL" validate "$TMP/probe2" 2>&1 | noise)"; rc=$?
[ $rc -eq 1 ] && grep -q 'needs probe_basis' <<<"$out" && grep -q 'MULTI_INPUT needs at least two runnable' <<<"$out" && ok "probe: probe_basis required; a probe does not make a registry MULTI_INPUT" || bad "probe basis/coverage: $out"

# ---- Level 1 checker: lud's post-run residual check (CPU-only unit tests of lud_residual_check.py) ----------
out="$(python3 "$R/level1/lud/test_lud_residual_check.py" 2>&1)"; rc=$?
[ $rc -eq 0 ] && grep -q 'ALL PASSED' <<<"$out" && ok "lud residual checker: $(grep -c '^ok' <<<"$out") unit checks (PASS/FAIL/refusal, NaN, manifest)" || bad "lud residual checker: $(grep -v '^ok' <<<"$out" | head -3)"

# ---- 21. Level 1 `measure` runs CUDA with CUDA_MODULE_LOADING=EAGER; the NPB class materializer writes a manifest (2026-11-24) ----
# 21a. a fake Level 1 binary reports the module-loading mode it got: EAGER whatever the caller's shell says (the Level 1
#      ROI rule: no in-process warm-up any more, so a lazy module load would land in the benchmark's own timer); a Level 2
#      run.sh entry is left as the caller set it
FE="$TMP/eager"; mkdir -p "$FE/level1/eager" "$FE/build/fake"; : > "$FE/hpcperf_env.sh"
printf '#!/bin/sh\necho "loading=${CUDA_MODULE_LOADING:-unset}"\necho "skip_output=${HPCPERF_SKIP_OUTPUT:-unset}"\necho "time 1.0 s"\necho PASS\n' > "$FE/build/fake/eager_bin"; chmod +x "$FE/build/fake/eager_bin"
sed -e 's/benchmark: relarg/benchmark: eager/' -e 's#build/fake/fake_bin#build/fake/eager_bin#' -e 's/args: \[.*\], files: \[data\/in.txt\], /args: [], /' \
    "$TMP/relarg/level1/relarg/inputs.yaml" > "$FE/level1/eager/inputs.yaml"
CUDA_MODULE_LOADING=LAZY python3 "$TOOL" measure "$FE/level1/eager" a --out "$TMP/eager_out" --warmup 0 --reps 1 --timeout 30 >/dev/null 2>&1
printf '#!/bin/bash\necho "loading=${CUDA_MODULE_LOADING:-unset}"\necho "time 1.0 s"\necho PASS\n' > "$TMP/sel/level2/selapp/run.sh"
CUDA_MODULE_LOADING=LAZY python3 "$TOOL" measure "$TMP/sel/level2/selapp" big --out "$TMP/eager_l2" --warmup 0 --reps 1 --timeout 30 >/dev/null 2>&1
if /usr/bin/grep -q '^loading=EAGER$' "$TMP/eager_out/rep1/stdout.log" 2>/dev/null \
   && /usr/bin/grep -q '^skip_output=1$' "$TMP/eager_out/rep1/stdout.log" 2>/dev/null \
   && python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(d.get("engine_env") != {"CUDA_MODULE_LOADING": "EAGER", "HPCPERF_SKIP_OUTPUT": "1"})' "$TMP/eager_out/measurement.json" 2>/dev/null \
   && /usr/bin/grep -q '^loading=LAZY$' "$TMP/eager_l2/rep1/stdout.log" 2>/dev/null; then
    ok "measure: Level 1 runs with CUDA_MODULE_LOADING=EAGER (caller LAZY) and HPCPERF_SKIP_OUTPUT=1, recorded as engine_env; a Level 2 run.sh keeps the caller's value"
else
    bad "measure EAGER: L1 $(head -1 "$TMP/eager_out/rep1/stdout.log" 2>/dev/null) / L2 $(head -1 "$TMP/eager_l2/rep1/stdout.log" 2>/dev/null)"
fi
# 21b. npb_materialize_class.sh (cmake shim, no compiler): the manifest names every copied file with its sha256 and source, and the
#      class header; hidden files are not sources; the vendored tree is untouched; a re-materialization after a source change rewrites it
NP="$TMP/npbm"; mkdir -p "$NP/tools/inputs" "$NP/level1/cg/cuda" "$NP/level1/cg/common" "$NP/level1/cg/inputs" "$NP/shim"
cp "$R/tools/inputs/npb_materialize_class.sh" "$NP/tools/inputs/"
echo 'project(cg)' > "$NP/level1/cg/CMakeLists.txt"; echo 'int main(){}' > "$NP/level1/cg/cuda/cg.cu"; echo 'x' > "$NP/level1/cg/cuda/.hidden"
echo '#define CLASS B' > "$NP/level1/cg/cuda/npbparams.hpp"; echo 'c' > "$NP/level1/cg/common/c.cpp"; echo '#define CLASS C' > "$NP/level1/cg/inputs/npbparams.C.hpp"
cat > "$NP/shim/cmake" <<'EOF'
#!/bin/sh
# cmake shim: configure does nothing, --build writes a fake executable named by --target
if [ "$1" = --build ]; then t="$(echo "$*" | sed 's/.*--target //')"; printf '#!/bin/sh\n' > "$2/$t"; chmod +x "$2/$t"; fi
exit 0
EOF
chmod +x "$NP/shim/cmake"
PATH="$NP/shim:$PATH" bash "$NP/tools/inputs/npb_materialize_class.sh" cg C >/dev/null 2>&1; rc1=$?
cp "$NP/build/cg/cuda-classC/materialize_manifest.json" "$TMP/npbm1.json" 2>/dev/null
echo '// changed' >> "$NP/level1/cg/cuda/cg.cu"
PATH="$NP/shim:$PATH" bash "$NP/tools/inputs/npb_materialize_class.sh" cg C >/dev/null 2>&1; rc2=$?
python3 - "$NP" "$TMP/npbm1.json" "$rc1" "$rc2" <<'PY' && ok "npb_materialize_class: materialize_manifest.json lists every copied file (sha256 + source) and the class header; hidden files left out; vendored tree untouched; rewritten after a source change" || bad "npb_materialize_class manifest"
import hashlib, json, os, sys
root, first, rc1, rc2 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
cx = os.path.join(root, "build/cg/cuda-classC")
m = json.load(open(os.path.join(cx, "materialize_manifest.json"))); m1 = json.load(open(first))
assert rc1 == "0" and rc2 == "0", (rc1, rc2)
assert m["schema"] == "hpcperf-npb-class-manifest-1" and m["benchmark"] == "cg" and m["class"] == "C", m
assert m["header"] == {"path": "level1/cg/inputs/npbparams.C.hpp", "sha256": sha(os.path.join(root, "level1/cg/inputs/npbparams.C.hpp"))}, m["header"]
files = {f["copy"]: f for f in m["files"]}
assert sorted(files) == ["src/CMakeLists.txt", "src/common/c.cpp", "src/cuda/cg.cu", "src/cuda/npbparams.hpp"], sorted(files)
for c, f in files.items():
    assert f["sha256"] == sha(os.path.join(cx, c)), c
    assert f["sha256"] == sha(os.path.join(root, f["source"])), c
assert files["src/cuda/npbparams.hpp"]["source"] == "level1/cg/inputs/npbparams.C.hpp"
assert open(os.path.join(root, "level1/cg/cuda/npbparams.hpp")).read() == "#define CLASS B\n"       # vendored tree untouched
assert {f["copy"]: f["sha256"] for f in m1["files"]}["src/cuda/cg.cu"] != files["src/cuda/cg.cu"]["sha256"]
PY

# ---- 22. versions (several implementations of one task, one executable per version) and timing.kind roi (2026-11-24) ----
# A fake Level 1 benchmark `vb` with versions k1 / k2: each executable prints its name and writes an ROI log as the
# markers do (B/E pairs, an excluded interval) when HPCPERF_ROI_LOG is set; timing.kind roi reads that log.
VR="$TMP/ver"; mkdir -p "$VR/level1/vb/cuda/impl" "$VR/build/vb/cuda"; : > "$VR/hpcperf_env.sh"
echo '// k1' > "$VR/level1/vb/cuda/impl/k1.cu"; echo '// k2' > "$VR/level1/vb/cuda/impl/k2.cu"
for v in k1 k2; do
cat > "$VR/build/vb/cuda/vb_${v}_cuda" <<EOF
#!/bin/sh
echo "impl=$v args=\$*"
if [ -n "\${HPCPERF_ROI_LOG:-}" ]; then
  printf '# hpcperf-roi-log 2\npid %s\nrank -\nexe %s\ncwd %s\nargv ["x"]\nB 1000 5000\nE 2001000 2005000\nx 500000 1\nB 3000000 3005000\nE 3250000 3255000\n' "\$\$" "\$0" "\$(pwd)" > "\$HPCPERF_ROI_LOG.\$\$"
fi
echo PASS
EOF
chmod +x "$VR/build/vb/cuda/vb_${v}_cuda"
done
cat > "$VR/level1/vb/inputs.yaml" <<'EOF'
schema: hpcperf-inputs-1
benchmark: vb
level: 1
selector: null
default_input: a
entry:
  kind: binary
  path: build/vb/cuda/vb_{version}_cuda
versions:
  - {id: k1, impl: cuda/impl/k1.cu, outputs: [r.k1], summary: first kernel}
  - {id: k2, impl: cuda/impl/k2.cu, summary: second kernel}
timing: {scope: 'the ROI markers (Level 1 rule)', kind: roi}
baseline:
  quantities:
    - {name: pass_marker, regex: '^PASS$', compare: {rule: present}}
inputs:
  - {id: a, case: c, variant: default, source: {kind: custom, derivation: test}, params: {n: 1}, args: ['7'], backends_validated: []}
  - {id: b, case: c, variant: size, source: {kind: custom, derivation: test}, params: {n: 2}, args: ['9'], backends_validated: []}
EOF
out="$(python3 "$TOOL" validate "$VR/level1/vb" 2>&1 | noise)"; rc=$?
vl="$(python3 "$TOOL" versions "$VR/level1/vb" 2>/dev/null)"
if [ $rc -eq 0 ] && grep -q ': OK' <<<"$out" && [ "$(wc -l <<<"$vl")" = 2 ] && grep -q $'^k1\tbuild/vb/cuda/vb_k1_cuda\tcuda/impl/k1.cu\tfirst kernel$' <<<"$vl"; then
    ok "versions: a valid versions block validates; \`versions\` lists id, executable (placeholder resolved), implementation, summary"
else bad "versions valid: rc=$rc $out / $vl"; fi
# 22b. schema refusals of the versions block and of the placeholder rule
vbad() {   # vbad <label> <expected message> ; sed program on stdin applied to the valid inputs.yaml
    local d="$TMP/vbad_$1"; mkdir -p "$d/level1/vb"; cp -r "$VR/level1/vb/cuda" "$d/level1/vb/"; : > "$d/hpcperf_env.sh"
    sed -f /dev/stdin "$VR/level1/vb/inputs.yaml" > "$d/level1/vb/inputs.yaml"
    local o; o="$(python3 "$TOOL" validate "$d/level1/vb" 2>&1 | noise)"
    { [ "${PIPESTATUS[0]}" != 0 ] || ! grep -q ': OK' <<<"$o"; } && grep -qF -- "$2" <<<"$o" && return 0
    echo "$1: $o"; return 1
}
vb_fail=""
vbad badid  "id must match [a-z0-9_]+"       <<<'s/{id: k2,/{id: K-2,/' || vb_fail="$vb_fail badid"
vbad dupid  "duplicate version id 'k1'"       <<<'s/{id: k2,/{id: k1,/' || vb_fail="$vb_fail dupid"
vbad noimpl "does not exist under the benchmark directory" <<<'s#cuda/impl/k2.cu#cuda/impl/missing.cu#' || vb_fail="$vb_fail noimpl"
vbad absimpl "relative to the benchmark directory" <<<'s#impl: cuda/impl/k2.cu#impl: /etc/passwd#' || vb_fail="$vb_fail absimpl"
vbad upimpl "relative to the benchmark directory" <<<'s#impl: cuda/impl/k2.cu#impl: ../vb/cuda/impl/k2.cu#' || vb_fail="$vb_fail upimpl"
vbad outs   "outputs must be a list of output names" <<<'s/outputs: \[r.k1\]/outputs: r.k1/' || vb_fail="$vb_fail outs"
vbad nosum  "summary must be one line"        <<<'s/, summary: second kernel//' || vb_fail="$vb_fail nosum"
vbad extra  "unknown key 'kernel'"            <<<'s/summary: second kernel}/summary: second kernel, kernel: x}/' || vb_fail="$vb_fail extra"
vbad nohold "must contain the literal placeholder {version} exactly once" <<<'s#vb_{version}_cuda#vb_cuda#' || vb_fail="$vb_fail noplaceholder"
vbad twice  "must contain the literal placeholder {version} exactly once" <<<'s#build/vb/cuda/vb_{version}_cuda#build/{version}/vb_{version}_cuda#' || vb_fail="$vb_fail twice"
vbad empty  "versions must be a non-empty list" <<<'/^  - {id: k[12],/d' || vb_fail="$vb_fail empty"
vbad noblk  "contains {version} but the benchmark has no versions block" <<<'/^versions:/,/^  - {id: k2/d' || vb_fail="$vb_fail placeholder-without-block"
vbad runsh  "versions apply to a binary entry" <<<'s#^  kind: binary#  kind: run.sh#; s#^selector: null#selector: HPCPERF_VB_INPUT#' || vb_fail="$vb_fail runsh"
[ -z "$vb_fail" ] && ok "versions: refused -- bad / duplicate id, missing / absolute / escaping impl, outputs not a list, no summary, unknown key, entry without (or with a doubled) {version}, empty block, {version} without a block, a run.sh entry" \
                  || bad "versions schema:$vb_fail"
# outputs is informational: a name that no golden reference holds is accepted (not validated against references)
out="$(vbad ghost "OK" <<<'s/outputs: \[r.k1\]/outputs: [no.such.output]/' 2>&1)"
python3 "$TOOL" validate "$TMP/vbad_ghost/level1/vb" >/dev/null 2>&1 && ok "versions: outputs is an optional informational list (never checked against references)" || bad "versions outputs rejected: $out"
# 22c. measure: --version required for a versioned benchmark (ids listed), refused for an unversioned one, unknown refused; nothing run
python3 "$TOOL" measure "$VR/level1/vb" a --out "$TMP/vm_none" --warmup 0 --reps 1 >/dev/null 2>"$TMP/e"; rc1=$?; e1="$(cat "$TMP/e")"
python3 "$TOOL" measure "$VR/level1/vb" a --out "$TMP/vm_bad" --version k9 --warmup 0 --reps 1 >/dev/null 2>"$TMP/e"; rc2=$?; e2="$(cat "$TMP/e")"
python3 "$TOOL" measure "$FR/level1/fake" a --out "$TMP/vm_unv" --version k1 --warmup 0 --reps 1 >/dev/null 2>"$TMP/e"; rc3=$?; e3="$(cat "$TMP/e")"
if [ $rc1 = 2 ] && grep -q 'has versions (k1, k2)' <<<"$e1" && [ $rc2 = 2 ] && grep -q "unknown version 'k9'" <<<"$e2" \
   && [ $rc3 = 2 ] && grep -q 'has no versions block' <<<"$e3" && [ ! -e "$TMP/vm_none" ] && [ ! -e "$TMP/vm_bad" ] && [ ! -e "$TMP/vm_unv" ]; then
    ok "measure: no --version for a versioned benchmark -> exit 2 naming the ids; unknown version -> 2; --version for an unversioned one -> 2; nothing run or written"
else bad "measure --version refusals: $rc1/$rc2/$rc3 $e1 | $e2 | $e3"; fi
# 22d. measure --version k2 runs k2's executable; the record names the version; the ROI log is the timer
HPCPERF_ROI_LOG="$TMP/leak/roi" python3 "$TOOL" measure "$VR/level1/vb" a --out "$TMP/vm_k2" --version k2 --warmup 1 --reps 2 --timeout 30 >"$TMP/vm_k2.out" 2>&1; rc=$?
python3 - "$TMP/vm_k2" "$rc" "$TMP/leak" <<'PY2' && ok "measure --version k2: k2's executable with the input's args, version in measurement.json / baseline.json, workload without it; ROI-log timer = sum(E-B) - excluded (1.75 ms), timing_status ROI; the caller's HPCPERF_ROI_LOG never reached a run" || bad "measure --version k2: $(tail -3 "$TMP/vm_k2.out")"
import json, os, sys
out, rc, leak = sys.argv[1], int(sys.argv[2]), sys.argv[3]
m = json.load(open(os.path.join(out, "measurement.json"))); b = json.load(open(os.path.join(out, "baseline.json")))
assert rc == 0, rc
assert m["version"] == "k2" and b["version"] == "k2", (m.get("version"), b.get("version"))
assert m["command"][0].endswith("/build/vb/cuda/vb_k2_cuda") and m["command"][1:] == ["7"], m["command"]
assert "version" not in b["workload"] and b["workload"]["input_id"] == "a", b["workload"]
assert open(os.path.join(out, "rep1", "stdout.log")).read().startswith("impl=k2 args=7"), "not k2's executable"
runs = [r for r in m["runs"] if r["measured"]]
assert len(runs) == 2 and all(abs(r["main_compute_s"] - 0.00175) < 1e-12 for r in runs), [r.get("main_compute_s") for r in runs]
assert runs[0]["timing"]["kind"] == "roi" and runs[0]["timing"]["roi"]["entries"] == 2 and abs(runs[0]["timing"]["roi"]["excluded_s"] - 0.0005) < 1e-12
s = m["summary"]
assert s["timing_status"] == "ROI" and s["timing_ok"] and s["run_completed"], s
assert not os.path.exists(leak), "the caller's HPCPERF_ROI_LOG was passed to a run"
PY2
# 22e. the ROI-log reader: the same value as tools/timing/analysis.py; refusals; several processes -> the slowest
RL="$TMP/roilogs"; mkdir -p "$RL/ok" "$RL/two" "$RL/unt" "$RL/v1" "$RL/ovf" "$RL/none" "$RL/noentry" "$RL/unm"
printf '# hpcperf-roi-log 2\npid 1\nB 0 0\nE 1000000 1000000\nx 250000 2\nB 2000000 2000000\nE 2500000 2500000\n' > "$RL/ok/roi.1"
cp "$RL/ok/roi.1" "$RL/two/roi.1"; printf '# hpcperf-roi-log 2\npid 2\nB 0 0\nE 3000000 3000000\n' > "$RL/two/roi.2"
printf '# hpcperf-roi-log 2\npid 3\nB 0 0\nU 1000 1000\n' > "$RL/unt/roi.3"
printf '# hpcperf-roi-log 1\npid 4\nB 0 0\nE 10 10\n' > "$RL/v1/roi.4"
printf '# hpcperf-roi-log 2\npid 5\nB 0 0\nE 10 10\noverflow 3\n' > "$RL/ovf/roi.5"
printf '# hpcperf-roi-log 2\npid 6\nargv ["x"]\n' > "$RL/noentry/roi.6"
printf '# hpcperf-roi-log 2\npid 7\nB 0 0\nE 10 10\nunmatched_end 1\n' > "$RL/unm/roi.7"
echo "stdout" > "$RL/ok/stdout.log"; echo "stdout" > "$RL/none/stdout.log"
python3 - "$R" "$RL" <<'PY2' && ok "roi timer: run dir / ROI log / stdout log next to it read alike, value equal to tools/timing/analysis.clean_roi (excludes subtracted, slowest process); refused: no log, no entry, unended ROI, log version 1, overflow, END without BEGIN" || bad "roi timer reader"
import os, sys
R, RL = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(R, "tools", "inputs")); sys.path.insert(0, os.path.join(R, "tools", "timing"))
import hpcperf_inputs as hi, analysis
def ana(d):
    logs = [analysis.parse_roi_log(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith("roi.")]
    return analysis.clean_roi(logs)["wall_ns"] * 1e-9
for p in (os.path.join(RL, "ok"), os.path.join(RL, "ok", "roi.1"), os.path.join(RL, "ok", "stdout.log")):
    t = hi.read_roi_timer(p)
    assert abs(t["seconds"] - 0.00125) < 1e-15 and abs(t["seconds"] - ana(os.path.join(RL, "ok"))) < 1e-15, (p, t["seconds"])
t = hi.read_roi_timer(os.path.join(RL, "two"))
assert t["roi"]["processes"] == 2 and abs(t["seconds"] - 0.003) < 1e-15 and abs(t["seconds"] - ana(os.path.join(RL, "two"))) < 1e-15, t
for d, msg in (("none", "ROI_MISSING"), ("noentry", "ROI_MISSING"), ("unt", "ROI_UNTERMINATED"), ("v1", "version 1"),
               ("ovf", "overflow"), ("unm", "END without BEGIN")):
    try:
        hi.read_roi_timer(os.path.join(RL, d, "stdout.log") if d == "none" else os.path.join(RL, d)); raise SystemExit(f"{d}: accepted")
    except hi.InputError as ex:
        assert msg in str(ex), (d, str(ex))
PY2
t="$(python3 "$TOOL" parse-timing "$VR/level1/vb" "$RL/ok/stdout.log" 2>&1 | noise)"; rc=$?
python3 "$TOOL" parse-timing "$VR/level1/vb" "$RL/unt/roi.3" >/dev/null 2>"$TMP/e"; rc2=$?
python3 - "$t" <<'PY2' && [ $rc = 0 ] && [ $rc2 = 1 ] && grep -q ROI_UNTERMINATED "$TMP/e" && ok "parse-timing: a roi timer reads the ROI logs next to the given log (main_compute_s 1.25 ms); an unended ROI -> exit 1" || bad "parse-timing roi: rc=$rc/$rc2 $t"
import json, sys; d = json.loads(sys.argv[1]); assert abs(d["main_compute_s"] - 0.00125) < 1e-15 and d["kind"] == "roi", d
PY2
# 22f. timing.kind roi is the Level 1 ROI log of a binary entry and the main timer only; no stdout fields
rbad=""
vbad roiregex "a roi timer is the ROI log" <<<"s/kind: roi}/kind: roi, regex: 'x (?P<value>.*)', select: only}/" || rbad="$rbad regex"
vbad roiunit  "a roi timer is in seconds" <<<'s/kind: roi}/kind: roi, unit: ms}/' || rbad="$rbad unit"
vbad roisec   "a secondary timer is a stdout line" <<<"s/kind: roi}/kind: roi, secondary: [{name: s, scope: x, kind: roi}]}/" || rbad="$rbad secondary"
vbad roil2    "kind roi is the Level 1 ROI log of a binary entry" <<<'s/^level: 1/level: 2/' || rbad="$rbad level2"
vbad roikind  "kind must be total | per_iteration | per_step | none | app_timer | roi" <<<"s/kind: roi}/kind: roix, regex: 'x (?P<value>.*)', unit: s, select: only}/" || rbad="$rbad kind"
[ -z "$rbad" ] && ok "timing.kind roi: refused with a regex / select, another unit, as a secondary timer, outside Level 1; the kind list names roi" || bad "timing.kind roi schema:$rbad"
# 22g. identity --version: version, executable and implementation next to an unchanged workload identity; refusals
python3 "$TOOL" identity "$VR/level1/vb" a --version k1 > "$TMP/idk1.json" 2>/dev/null; r1=$?
python3 "$TOOL" identity "$VR/level1/vb" a > "$TMP/id0.json" 2>/dev/null; r0=$?
python3 "$TOOL" identity "$VR/level1/vb" a --version k7 >/dev/null 2>"$TMP/e"; r7=$?
python3 "$TOOL" identity "$FR/level1/fake" a --version k1 >/dev/null 2>"$TMP/e2"; ru=$?
python3 - "$TMP/idk1.json" "$TMP/id0.json" "$R" <<'PY2' && [ $r1 = 0 ] && [ $r0 = 0 ] && [ $r7 = 2 ] && [ $ru = 2 ] && grep -q 'has no versions block' "$TMP/e2" \
    && ok "identity --version: names the version, its executable and implementation sha256 next to the SAME workload identity; unknown version / a version of an unversioned benchmark -> exit 2" || bad "identity --version: $r1/$r0/$r7/$ru"
import hashlib, json, sys, os
k1, v0 = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert k1["version"] == "k1" and k1["executable"] == "build/vb/cuda/vb_k1_cuda" and k1["complete"], k1
assert k1["version_impl"]["path"].endswith("level1/vb/cuda/impl/k1.cu"), k1["version_impl"]
assert "version" not in v0 and "executable" not in v0 and k1["workload"] == v0["workload"], "version leaked into the workload identity"
PY2
# 22h. check: no version selection -> refused for a benchmark with versions (exit 2), even as a dry run
cat >> "$VR/level1/vb/inputs.yaml" <<'EOF'
check: {kind: post_run, pass_regex: '^PASS$', basis: test, covers: all}
EOF
python3 "$TOOL" validate "$VR/level1/vb" >/dev/null 2>&1; rv=$?
python3 "$TOOL" check "$VR/level1/vb" a --out "$TMP/vchk" --dry-run >/dev/null 2>"$TMP/e"; rc=$?
[ $rv = 0 ] && [ $rc = 2 ] && grep -q 'has versions (k1, k2): `check` runs no version-specific executable' "$TMP/e" && [ ! -e "$TMP/vchk" ] \
    && ok "check: refused (exit 2) for a benchmark with versions -- its check block still validates; nothing run" || bad "check versioned: validate=$rv rc=$rc $(cat "$TMP/e")"

# ---- 23. Level 1 size tiers (`tiers:` block, tier s|m|l / tier_group / footprint_bytes; 2026-11-24) ----
# A fake Level 1 benchmark `tb` with two tier groups (f32, f64) of three tiers each, one correctness probe and one
# further performance input that is not a tier.
TB="$TMP/tiers"; mkdir -p "$TB/level1/tb" "$TB/build/tb/cuda"; : > "$TB/hpcperf_env.sh"
printf '#!/bin/sh\necho PASS\n' > "$TB/build/tb/cuda/tb_cuda"; chmod +x "$TB/build/tb/cuda/tb_cuda"
python3 - "$TB/level1/tb/inputs.yaml" <<'PY2'
import sys
L = ["schema: hpcperf-inputs-1", "benchmark: tb", "level: 1", "selector: null", "default_input: f32-m",
     "entry: {kind: binary, path: build/tb/cuda/tb_cuda}", "timing: {scope: 'the ROI markers', kind: roi}",
     "baseline:", "  quantities:", "    - {name: pass_marker, regex: '^PASS$', compare: {rule: present}}",
     "tiers:", "  basis: footprint", "  scaled: [n]", "  fixed: 'reps 1 (pure repetition)'", "  groups: [f32, f64]",
     "  note: 'footprint = 2 x n x sizeof(type)'", "inputs:"]
for g, w in (("f32", 4), ("f64", 8)):
    for k, t in enumerate(("s", "m", "l")):
        n = 1 << (20 + 3 * k)
        L.append(f"  - {{id: {g}-{t}, case: c, variant: size, tier: {t}, tier_group: {g}, footprint_bytes: {2 * n * w}, "
                 f"source: {{kind: custom, derivation: test}}, params: {{n: {n}, type: {g}, reps: 1}}, args: ['{n}', '{g}'], backends_validated: []}}")
L.append("  - {id: extra, case: c, variant: size, source: {kind: custom, derivation: test}, params: {n: 5, type: f32, reps: 9}, "
         "args: ['5', 'f32'], backends_validated: []}")
L.append("  - {id: probe, case: c, variant: parameter, purpose: correctness-probe, probe_basis: 'detects a constant output', "
         "source: {kind: custom, derivation: test}, params: {n: 7, type: f32, reps: 1}, args: ['7', 'f32'], backends_validated: []}")
open(sys.argv[1], "w").write("\n".join(L) + "\n")
PY2
out="$(python3 "$TOOL" validate "$TB/level1/tb" 2>&1 | noise)"; rc=$?
[ $rc -eq 0 ] && grep -q ': OK (8 inputs)' <<<"$out" && ok "tiers: two groups x s/m/l, a further non-tier performance input and a probe validate" || bad "tiers valid: rc=$rc $out"
tbad() {   # tbad <label> <expected message> ; sed program on stdin applied to the valid tiered inputs.yaml
    local d="$TMP/tbad_$1"; mkdir -p "$d/level1/tb"; : > "$d/hpcperf_env.sh"
    sed -f /dev/stdin "$TB/level1/tb/inputs.yaml" > "$d/level1/tb/inputs.yaml"
    local o; o="$(python3 "$TOOL" validate "$d/level1/tb" 2>&1 | noise)"
    { [ "${PIPESTATUS[0]}" != 0 ] || ! grep -q ': OK' <<<"$o"; } && grep -qF -- "$2" <<<"$o" && return 0
    echo "$1: $o"; return 1
}
tb_fail=""
tbad basis   "tiers.basis must be one of"                   <<<'s/^  basis: footprint/  basis: size/' || tb_fail="$tb_fail basis"
tbad scaled  "tiers.scaled must be a non-empty list"        <<<'s/^  scaled: \[n\]/  scaled: []/' || tb_fail="$tb_fail scaled"
tbad fixed   "tiers.fixed must state what is held constant" <<<'/^  fixed:/d' || tb_fail="$tb_fail fixed"
tbad tkey    "tiers: unknown key 'sizes'"                   <<<'s/^  note:/  sizes: x\n  note:/' || tb_fail="$tb_fail key"
tbad groups  "tiers.groups must be a non-empty list of distinct ids" <<<'s/^  groups: \[f32, f64\]/  groups: [f32, f32]/' || tb_fail="$tb_fail groups"
tbad tierxl  "tier must be one of s, m, l (got 'xl')"       <<<'s/id: f32-l, case: c, variant: size, tier: l,/id: f32-l, case: c, variant: size, tier: xl,/' || tb_fail="$tb_fail tierxl"
tbad tierint "tier must be one of s, m, l (got 3)"          <<<'s/id: f32-l, case: c, variant: size, tier: l,/id: f32-l, case: c, variant: size, tier: 3,/' || tb_fail="$tb_fail tierint"
tbad twice   "tier group 'f32': tiers ['s', 'm', 'm'], expected exactly one input per tier s, m, l" <<<'s/id: f32-l, case: c, variant: size, tier: l,/id: f32-l, case: c, variant: size, tier: m,/' || tb_fail="$tb_fail twice"
tbad missing "tier group 'f64': tiers ['s', 'l'], expected exactly one input per tier s, m, l" <<<'/id: f64-m,/d' || tb_fail="$tb_fail missing"
tbad nofp    "footprint_bytes must be a positive integer"   <<<'s/\(id: f64-m, .*\)footprint_bytes: [0-9]*/\1footprint_bytes: 0/' || tb_fail="$tb_fail nofp"
tbad order   "footprint_bytes must grow with the tier"      <<<'s/\(id: f64-l, .*\)footprint_bytes: [0-9]*/\1footprint_bytes: 1/' || tb_fail="$tb_fail order"
tbad group   "tier_group 'f16' is not one of tiers.groups"  <<<'s/tier: s, tier_group: f64,/tier: s, tier_group: f16,/' || tb_fail="$tb_fail group"
tbad nogroups "tier_group without tiers.groups"             <<<'/^  groups:/d' || tb_fail="$tb_fail nogroups"
tbad scaledp "scaled parameter 'n' missing from params"     <<<'s/\(id: f32-m, .*\)params: {n: [0-9]*, /\1params: {/' || tb_fail="$tb_fail scaledp"
tbad fixedp  "parameter 'reps' is not scaled but differs between tiers" <<<'s/\(id: f32-l, .*\)reps: 1}/\1reps: 100}/' || tb_fail="$tb_fail fixedp"
tbad probe   "a correctness-probe input is not a size tier" <<<'s/purpose: correctness-probe,/purpose: correctness-probe, tier: s,/' || tb_fail="$tb_fail probe"
tbad noblock "carries tier fields but the benchmark has no \`tiers:\` block" <<<'/^tiers:/,/^  note:/d' || tb_fail="$tb_fail noblock"
tbad dflt    "default_input 'extra' is not a tier"          <<<'s/^default_input: f32-m/default_input: extra/' || tb_fail="$tb_fail default"
[ -z "$tb_fail" ] && ok "tiers: basis, scaled, fixed, unknown keys, groups, a tier outside s/m/l (name or number), one input per tier and group, a missing tier, footprint value and order, unknown group, group without groups, scaled param, a fixed param that differs, a tiered probe, tier fields without a block and an untiered default are refused" || bad "tiers schema:$tb_fail"
python3 "$TOOL" identity "$TB/level1/tb" f64-m > "$TMP/idt.json" 2>/dev/null; rc=$?
python3 - "$TMP/idt.json" <<'PY2' && [ $rc = 0 ] && ok "identity: a tier carries {tier, tier_group, footprint_bytes} next to, not inside, the workload identity" || bad "identity tier: rc=$rc"
import json, sys; d = json.load(open(sys.argv[1]))
assert d["tier"] == {"tier": "m", "tier_group": "f64", "footprint_bytes": 2 * (1 << 23) * 8}, d.get("tier")
assert "tier" not in d["workload"] and "tier" not in d["workload"]["params"], d["workload"]
PY2
# 23b. every committed Level 1 benchmark registers the three size tiers (a tiers block; validate OK)
python3 - "$R" <<'PY2' && ok "every committed Level 1 benchmark registers size tiers s / m / l (a tiers block; validate OK)" || bad "Level 1 tiers coverage"
import glob, os, subprocess, sys, yaml
R = sys.argv[1]; bad = []
for f in sorted(glob.glob(os.path.join(R, "level1/*/inputs.yaml"))):
    d = yaml.safe_load(open(f)); b = os.path.basename(os.path.dirname(f))
    if not isinstance(d.get("tiers"), dict):
        bad.append(f"{b}: no tiers block"); continue
    r = subprocess.run([sys.executable, os.path.join(R, "tools/inputs/hpcperf_inputs.py"), "validate", os.path.dirname(f)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        bad.append(f"{b}: validate rc {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
if bad:
    print("\n".join(bad)); sys.exit(1)
PY2

echo; echo "inputs tests: $pass passed, $failn failed, $skip skipped"
[ $failn -eq 0 ]
