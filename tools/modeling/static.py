#!/usr/bin/env python3
"""Build-time facts of the kernels in a CUDA executable: what a compiler change shows before any run.

    static.py <executable> ...                   one JSON line per executable
    static.py --level1 <benchmark> <input_id>    the executable the Level 1 registry runs for that input

Per kernel (mangled name), from `cuobjdump --dump-resource-usage`: registers per thread, stack, static
shared memory, local memory (spills), constant bank 0. From `cuobjdump -sass`: the number of SASS
instructions in the kernel's code and their split into classes (a static count of the code, not of
what executes). Only SASS of the architecture `--arch` (default: every one found; the JSON is keyed by it).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys

CLASSES = [   # first match wins; opcode = the mnemonic before the first '.'
    ("fp64", r"^D(ADD|MUL|FMA|SETP|MNMX)$"),
    ("fp32", r"^F(ADD|MUL|FMA|SETP|MNMX|SEL|CHK|SWZADD)$|^FFMA32I$|^FADD32I$|^FMUL32I$"),
    ("fp16", r"^H(ADD2|MUL2|FMA2|SETP2|MNMX2)(32I)?$"),
    ("mufu", r"^MUFU$"),
    ("tensor", r"^(HMMA|IMMA|DMMA|BMMA|QMMA|OMMA|UTC\w*)$"),
    ("int", r"^(IMAD|IADD3|IADD|VIADD|LOP3|LOP|SHF|SHL|SHR|IMNMX|VIMNMX|ISETP|LEA|IABS|POPC|FLO|BREV|PRMT|SGXT|BMSK|I2I|IDP)\w*$"),
    ("conv", r"^(F2F|F2I|I2F|F2IP|I2FP|FRND)$"),
    ("ld_global", r"^(LDG|LD)$"),
    ("st_global", r"^(STG|ST)$"),
    ("atomic_global", r"^(ATOMG|ATOM|RED|REDG)$"),
    ("shared", r"^(LDS|STS|LDSM|STSM|ATOMS)$"),
    ("local", r"^(LDL|STL)$"),
    ("const", r"^(LDC|ULDC|LDCU)$"),
    ("sync", r"^(BAR|BSYNC|BSSY|WARPSYNC|MEMBAR|DEPBAR|ERRBAR|CCTL|FENCE)$"),
    ("control", r"^(ENDCOLLECTIVE|BRA|BRX|JMP|JMX|CALL|RET|EXIT|BPT|BREAK|YIELD|NANOSLEEP|WARPGROUP\w*|ELECT|ACQBULK|VOTE|VOTEU|SHFL|MATCH|S2R|S2UR|CS2R|R2UR|NOP)$"),
    ("move", r"^(MOV|UMOV|SEL|P2R|R2P|PLOP3)$"),
    ("uniform", r"^U\w+$"),
]
INST = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P[T\d]+\s+)?([A-Z][A-Z0-9_]*)")


def run(*argv):
    p = subprocess.run(argv, capture_output=True, text=True)
    if p.returncode != 0:
        raise ValueError(f"{' '.join(argv)}: exit {p.returncode}: {p.stderr.strip()[:200]}")
    return p.stdout


def resource_usage(exe):
    """{arch: {mangled: {regs, stack_B, smem_static_B, local_B, const0_B}}}"""
    out, arch, name = {}, None, None
    for line in run("cuobjdump", "--dump-resource-usage", exe).splitlines():
        m = re.match(r"\s*arch = (\S+)", line)
        if m:
            arch = m.group(1)
            continue
        m = re.match(r"\s*Function (\S+):\s*$", line)
        if m:
            name = m.group(1)
            continue
        if name and "REG:" in line:
            kv = dict(re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", line))
            out.setdefault(arch, {})[name] = {"regs": int(kv.get("REG", 0)), "stack_B": int(kv.get("STACK", 0)),
                                              "smem_static_B": int(kv.get("SHARED", 0)), "local_B": int(kv.get("LOCAL", 0)),
                                              "const0_B": int(kv.get("CONSTANT[0]", 0))}
            name = None
    return out


def sass_mix(exe):
    """{arch: {mangled: {"sass_inst": n, "sass_classes": {class: n}}}}"""
    out, arch, name = {}, None, None
    rx = [(c, re.compile(p)) for c, p in CLASSES]
    for line in run("cuobjdump", "-sass", exe).splitlines():
        m = re.match(r"\s*arch = (\S+)", line)
        if m:
            arch = m.group(1)
            continue
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            name = m.group(1)
            out.setdefault(arch, {})[name] = {"sass_inst": 0, "sass_classes": {}}
            continue
        m = INST.search(line)
        if name and m:
            op = m.group(1)
            e = out[arch][name]
            e["sass_inst"] += 1
            cls = next((c for c, r in rx if r.match(op)), "other")
            e["sass_classes"][cls] = e["sass_classes"].get(cls, 0) + 1
    return out


def describe(exe, arch=None):
    with open(exe, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    res, mix = resource_usage(exe), sass_mix(exe)
    kernels = {}
    for a in sorted(set(res) | set(mix)):
        if arch and a != arch:
            continue
        for k in sorted(set(res.get(a, {})) | set(mix.get(a, {}))):
            kernels.setdefault(a, {})[k] = dict(res.get(a, {}).get(k, {}), **mix.get(a, {}).get(k, {}))
    return {"exe": exe, "sha256": digest, "archs": sorted(kernels), "kernels": kernels}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("exes", nargs="*")
    p.add_argument("--level1", nargs=2, metavar=("BENCHMARK", "INPUT_ID"))
    p.add_argument("--arch", help="keep only this SASS architecture (e.g. sm_100)")
    a = p.parse_args()
    exes = list(a.exes)
    if a.level1:
        import counters
        exes.append(counters.registry_row(*a.level1)["argv"][0])
    if not exes:
        p.error("give executables or --level1 BENCHMARK INPUT_ID")
    rc = 0
    for e in exes:
        try:
            print(json.dumps(describe(e, a.arch)), flush=True)
        except (OSError, ValueError) as exc:
            print(json.dumps({"exe": e, "error": str(exc)}), flush=True)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
