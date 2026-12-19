#!/usr/bin/env python3
"""Print accuracy and speedup of one experiment in the layout of Table 1.

Reads <experiment>/<model>/<benchmark>_<length>/<run>/ as written by scripts/.

* Acc: pass@1 for HumanEval and MBPP (after code extraction if
  tools/rescore_code.py was run), exact match for GSM8K,
  math_verify for MATH500 (x100).
* SpeedUp: decoding time of ``greedy`` / decoding time of the run, as in the
  paper. It is only meaningful when all runs use the same, otherwise idle GPU.
* Steps: decoding steps per sample.
* NFE: model evaluations per sample, a hardware-independent cost. A step with
  a beam of two sequences counts as two.
* Avg.: mean over the benchmark/length settings.

Usage: python tools/summarize.py outputs/main
"""

import json
import re
import statistics
import sys
from pathlib import Path

STATS = re.compile(r"\[soar\] steps=(\d+) nfe=(\d+) seconds=([\d.]+)")
METRICS = ("pass@1,", "pass_at_1,", "exact_match,flexible-extract", "math_verify,", "exact_match,")


def accuracy(run_dir):
    rescored = run_dir / "rescored.json"
    if rescored.is_file():
        return 100 * json.loads(rescored.read_text())["pass@1"]
    files = sorted(run_dir.glob("**/results_*.json"))
    if not files:
        return None
    results = next(iter(json.loads(files[-1].read_text())["results"].values()))
    for metric in METRICS:
        for key, value in results.items():
            if key.startswith(metric) and "stderr" not in key:
                return 100 * float(value)
    return None


def load(run_dir):
    acc = accuracy(run_dir)
    stats = STATS.findall((run_dir / "run.log").read_text(errors="replace"))
    if acc is None or not stats:
        return None
    return {"acc": acc, "n": len(stats),
            "steps": statistics.fmean(int(s[0]) for s in stats),
            "nfe": statistics.fmean(int(s[1]) for s in stats),
            "seconds": statistics.fmean(float(s[2]) for s in stats)}


def table(model_dir):
    cells, settings, runs = {}, [], []
    for log in sorted(model_dir.glob("*/*/run.log"), key=lambda p: p.stat().st_mtime):
        setting, run = log.parent.parent.name, log.parent.name
        cell = load(log.parent) if (log.parent / "done").is_file() else None
        if cell is None:
            print(f"[warn] unfinished: {log.parent}")
            continue
        cells[setting, run] = cell
        settings += [setting] if setting not in settings else []
        runs += [run] if run not in runs else []

    order = ("humaneval", "mbpp", "gsm8k", "math500")
    settings.sort(key=lambda s: (order.index(s.rsplit("_", 1)[0]), int(s.rsplit("_", 1)[1])))
    names = ["greedy", "adaptive_parallel", "pbs", "pbs_parallel", "soar"]
    runs.sort(key=lambda r: (names.index(r) if r in names else len(names), r))

    lines = ["| Method | | " + " | ".join(settings) + " | Avg. |", "|---|---|" + "---:|" * (len(settings) + 1)]
    for run in runs:
        row = {"Acc": [], "SpeedUp": [], "Steps": [], "NFE": []}
        for setting in settings:
            cell, ref = cells.get((setting, run)), cells.get((setting, "greedy"))
            comparable = cell and ref and cell["n"] == ref["n"]
            row["Acc"].append(cell and cell["acc"])
            row["SpeedUp"].append(ref["seconds"] / cell["seconds"] if comparable else None)
            row["Steps"].append(cell and cell["steps"])
            row["NFE"].append(cell and cell["nfe"])
        for label, values in row.items():
            if label == "SpeedUp" and run == "greedy":
                continue
            values.append(statistics.fmean(values) if None not in values else None)
            form = "×{:.2f}" if label == "SpeedUp" else "{:.1f}"
            text = ["-" if v is None else form.format(v) for v in values]
            lines.append(f"| {run if label == 'Acc' else ''} | {label} | " + " | ".join(text) + " |")
    return "\n".join(lines) if cells else None


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    experiment = Path(sys.argv[1])
    tables = []
    for model_dir in sorted(p for p in experiment.glob("*") if p.is_dir()):
        text = table(model_dir)
        if text:
            tables.append(f"### {experiment.name} / {model_dir.name}\n\n{text}\n")
    if not tables:
        print(f"No finished runs under {experiment}")
        return
    output = "\n".join(tables)
    (experiment / "summary.md").write_text(output)
    print("\n" + output)


if __name__ == "__main__":
    main()
