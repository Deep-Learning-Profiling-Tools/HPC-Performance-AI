#!/usr/bin/env python3
"""Generate one executable Python performance model per Level 1 CUDA benchmark."""

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def generate(benchmark, destination, model, effort):
    prompt = f"""Implement a standalone CUDA-only analytical performance model for
{benchmark.name} as an executable Python 3 script using only the standard library.
Create model.py directly in your current working directory, starting with
#!/usr/bin/env python3. The program must run offline, on a CPU, from any working
directory. Embed the registered workload parameters. The benchmark source directory
is {benchmark}. Use only that directory as evidence and leave its files untouched.
Do not read or use tools/modeling or previous models. Inspect inputs.yaml,
the targets built with BACKEND=CUDA, and the driver and sources those targets use.
Identify the timed region and model its elapsed time for every CUDA implementation
variant and registered input tier. Include host work inside the CUDA timed region.
Exclude other backends and cross-backend comparisons.

Define workload and hardware parameters with units. Derive operation counts,
memory traffic, transfers, launch counts, and relevant host costs from the code.
Show how the stage times combine, including synchronization or overlap where
supported by the source. For data-dependent work, give parameterized estimates
or bounds. Relate bottleneck predictions to problem size and machine parameters.
Document derivations, source paths, symbols, assumptions and calibration inputs
in comments or docstrings. Implement the equations as functions. Provide an
argparse CLI with --input and --variant choices and adjustable hardware parameters
with units. With no arguments, predict the registered default input and one
CUDA variant using clearly labeled illustrative hardware defaults. Print one
JSON object containing input, variant and predicted_seconds (a positive number).
Compute the prediction from the selected workload and hardware parameters.
Do not run the benchmark or invent measurements."""

    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        draft = Path(tmp) / "model.py"
        subprocess.run(
            ["codex", "exec", "--model", model, "-c", f'model_reasoning_effort="{effort}"',
             "--sandbox", "workspace-write", "--ephemeral", "--skip-git-repo-check", "-"],
            cwd=tmp, input=prompt, text=True, check=True,
        )
        if draft.is_symlink() or not draft.is_file():
            raise ValueError("Codex must create model.py as a regular file")
        with draft.open(encoding="utf-8") as source:
            if source.readline().rstrip() != "#!/usr/bin/env python3":
                raise ValueError("expected raw Python source with a Python 3 shebang")
        run = subprocess.run([sys.executable, "-I", "-B", str(draft)], cwd=tmp,
                             capture_output=True, text=True, timeout=30)
        if run.returncode:
            raise ValueError(f"model failed its default run: {run.stderr.strip()}")
        result = json.loads(run.stdout)
        for key in ("input", "variant"):
            if not isinstance(result, dict) or not isinstance(result.get(key), str) or not result[key]:
                raise ValueError(f"default prediction is missing a valid {key}")
        seconds = result.get("predicted_seconds")
        if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
            raise ValueError("default prediction must report positive finite predicted_seconds")
        draft.chmod(0o755)
        draft.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-6.2-astra", help="Codex model ID (default: %(default)s)")
    parser.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high", "xhigh", "max", "ultra"],
                        default="medium", help="Reasoning effort (default: %(default)s)")
    parser.add_argument("--force", action="store_true", help="Regenerate existing models")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.model):
        parser.error("expected a model ID containing only letters, digits, dots, underscores and hyphens")
    label = args.model.removeprefix("gpt-")
    label = "-".join(part.capitalize() for part in label.split("-"))
    output = ROOT / "modeling" / f"{label}-{args.thinking_level}"
    benchmarks = sorted(path.parent for path in (ROOT / "level1").glob("*/CMakeLists.txt")
                        if (path.parent / "cuda").is_dir())
    if not benchmarks:
        parser.error("no Level 1 CUDA benchmarks found")
    if output.parent.is_symlink() or output.is_symlink():
        parser.error(f"output directory uses a symlink: {output}")
    output.mkdir(parents=True, exist_ok=True)
    failed = False
    for benchmark in benchmarks:
        benchmark_output = output / benchmark.name
        if benchmark_output.is_symlink():
            parser.error(f"benchmark output directory is a symlink: {benchmark_output}")
        benchmark_output.mkdir(exist_ok=True)
        destination = benchmark_output / "model.py"
        if destination.is_symlink():
            parser.error(f"model destination is a symlink: {destination}")
        if destination.is_file() and destination.stat().st_size and not args.force:
            continue
        print(f"Generating {destination.relative_to(ROOT)}", flush=True)
        try:
            generate(benchmark, destination, args.model, args.thinking_level)
        except FileNotFoundError as exc:
            parser.exit(1, f"{exc}\n")
        except (subprocess.SubprocessError, ValueError) as exc:
            print(f"{benchmark.name}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
