#!/usr/bin/env python3
"""Predict Level 1 RTX A6000 ROI times and write a6000_prediction.json beside each model."""

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METADATA = (
    "case", "input_id", "version", "inputs_argv", "inputs_env", "platform",
    "device_product", "device_arch", "device_count", "device_memory_mib",
    "device_core_clock_max_mhz", "device_power_limit_w", "host_cpu_model",
)


def object_schema(properties):
    return dict(type="object", properties=properties, required=list(properties),
                additionalProperties=False)


STRING = {"type": "string"}
PLAN = object_schema({
    "workload": {"type": "integer"},
    "supported": {"type": "boolean"},
    "arguments": {"type": "array", "items": STRING},
    "method": STRING,
})
SCHEMA = object_schema({"plans": {"type": "array", "items": PLAN}})


def load_workloads(path):
    apps = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {*METADATA, "level", "status", "app", "roi_wall_s", "run_id"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing timing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if row["level"] != "1" or row["device_product"] != "RTX A6000":
                continue
            # Failed setup attempts may have no launch arguments.
            if row["status"] != "ok":
                continue
            key = tuple(row[field] for field in METADATA)
            runs = apps.setdefault(row["app"], {}).setdefault(key, [])
            seconds = float(row["roi_wall_s"])
            if not 0 < seconds < math.inf:
                raise ValueError(f"invalid ROI time in {row['app']} run {row['run_id']}")
            runs.append({"run_id": row["run_id"], "roi_wall_s": seconds})
    return apps


def ask_codex(tmp, benchmark, workloads, args):
    prompt = f"""Predict timed CUDA ROI wall seconds for {benchmark} on this RTX A6000
machine using the supplied model.py. Inspect its CLI, equations, and inputs.yaml
if provided. Use the launch arguments, case, and version to match the workload.
device_count is inventory; determine how many GPUs the workload actually uses.
For each zero-based workload index return the exact model.py argument list, one
token per entry, including appropriate A6000 hardware overrides. You may run
model.py to check the prediction. In method, document the workload mapping,
equations or stages, parameter values and units, rationale for effective rates
and retained defaults, and important uncertainties. Distinguish specifications
from assumptions. If the model cannot represent a workload, set supported to
false and explain why. For the fallback case model-default use the model's
default workload. Use only supplied files and metadata. Do not consult timing
results, previous predictions, or run benchmarks. The caller executes the final
arguments and records the numerical prediction.

Workloads in index order:
{json.dumps(workloads, indent=2)}"""
    schema = tmp / "schema.json"
    schema.write_text(json.dumps(SCHEMA))
    reply = tmp / "reply.json"
    subprocess.run(
        ["codex", "exec", "--model", args.model, "-c",
         f'model_reasoning_effort="{args.effort}"', "--sandbox", "read-only",
         "--ephemeral", "--skip-git-repo-check", "--output-schema", str(schema),
         "--output-last-message", str(reply), "-"],
        cwd=tmp, input=prompt, text=True, check=True,
    )
    plans = json.loads(reply.read_text())["plans"]
    if sorted(p["workload"] for p in plans) != list(range(len(workloads))):
        raise ValueError("Codex did not return exactly one plan per workload")
    return sorted(plans, key=lambda p: p["workload"])


def predict(folder, groups, args):
    workloads = [dict(zip(METADATA, key)) for key in groups]
    runs = list(groups.values())
    if not workloads:
        workloads = [{"case": "model-default", "device_product": "RTX A6000"}]
        runs = [[]]
    report = dict(benchmark=folder.name, codex_model=args.model,
                  reasoning_effort=args.effort, measurement_source=str(args.timing),
                  workloads=[])
    complete = True
    with tempfile.TemporaryDirectory() as workspace:
        tmp = Path(workspace)
        shutil.copyfile(folder / "model.py", tmp / "model.py")
        manifest = ROOT / "level1" / folder.name / "inputs.yaml"
        if manifest.exists():
            shutil.copyfile(manifest, tmp / "inputs.yaml")
        plans = ask_codex(tmp, folder.name, workloads, args)
        for metadata, plan, measurements in zip(workloads, plans, runs):
            entry = dict(metadata=metadata, method=plan["method"], arguments=plan["arguments"],
                         measurements=measurements)
            report["workloads"].append(entry)
            if not plan["supported"]:
                entry["status"] = "unsupported"
                complete = False
                continue
            try:
                command = [sys.executable, "-I", "-B", "model.py", *plan["arguments"]]
                proc = subprocess.run(command, cwd=tmp, capture_output=True, text=True,
                                      timeout=120, check=True)
                result = json.loads(proc.stdout)
                seconds = result["predicted_seconds"]
                if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
                    raise ValueError("expected positive finite predicted_seconds")
            except (ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
                entry.update(status="model_error", error=getattr(exc, "stderr", None) or str(exc))
                complete = False
                continue
            entry.update(status="compared" if measurements else "no_measurement", prediction=result)
            for run in measurements:
                ratio = seconds / run["roi_wall_s"]
                run.update(predicted_over_measured=ratio, signed_error_percent=100 * (ratio - 1))
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    Path(output.name).replace(folder / "a6000_prediction.json")
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_folder", type=Path, help="e.g. modeling/6.2-Astra-medium")
    parser.add_argument("--model", default="gpt-6.2-astra", help="Codex predictor model ID")
    parser.add_argument("--reasoning-effort", "--thinking-level", dest="effort", default="medium",
                        choices=("minimal", "low", "medium", "high", "xhigh", "max", "ultra"))
    parser.add_argument("--benchmark", help="process only this benchmark")
    parser.add_argument("--timing", type=Path, default=ROOT / "results/timing/summary_level1.csv")
    args = parser.parse_args()
    folders = sorted(p.parent for p in args.model_folder.glob("*/model.py")
                     if args.benchmark is None or p.parent.name == args.benchmark)
    if not folders:
        parser.error("no matching benchmark model.py files")
    try:
        apps = load_workloads(args.timing)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not shutil.which("codex"):
        parser.error("codex executable not found")
    failed = False
    for folder in folders:
        print(f"Predicting {folder.name}", flush=True)
        try:
            if not predict(folder, apps.get(folder.name, {}), args):
                print(f"{folder}: incomplete predictions, see a6000_prediction.json", file=sys.stderr)
                failed = True
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            print(f"{folder}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
