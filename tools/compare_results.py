#!/usr/bin/env python3
"""Compare your block-diffusion runs with the released ones in results/.

For every finished run, on the questions it covers (also with LIMIT): how many
answers are identical, and accuracy, steps and NFE next to the released values.
Small differences are normal on other hardware or PyTorch versions.

Usage: python tools/compare_results.py outputs/block_diffusion
"""

import gzip
import json
import statistics
import sys
from pathlib import Path

from summarize import STATS

RELEASED = Path(__file__).resolve().parent.parent / "results"
METRICS = ("pass@1", "pass_at_1", "math_verify", "exact_match")


def load_run(run_dir):
    """Per question: answer, correct. Plus (steps, nfe, seconds) in log order,
    which is question order for runs on one GPU."""
    samples = {}
    for line in sorted(run_dir.glob("**/samples_*.jsonl"))[-1].open():
        sample = json.loads(line)
        if sample["filter"] == "strict-match":       # GSM8K is scored with flexible-extract
            continue
        metric = next(m for m in METRICS if m in sample)
        samples[sample["doc_id"]] = {"correct": bool(float(sample[metric])), "answer": sample["resps"][0][0]}
    rescored = run_dir / "rescored.json"
    if rescored.is_file():
        passed = set(json.loads(rescored.read_text())["passed"])
        for doc_id, sample in samples.items():
            sample["correct"] = doc_id in passed
    stats = [(int(a), int(b), float(c))
             for a, b, c in STATS.findall((run_dir / "run.log").read_text(errors="replace"))]
    return dict(sorted(samples.items())), stats


def load_released(benchmark):
    with gzip.open(RELEASED / f"{benchmark}.jsonl.gz", "rt", encoding="utf-8") as file:
        return {row["doc_id"]: row for row in map(json.loads, file)}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rows = []
    for done in sorted(Path(sys.argv[1]).glob("llada_block/*_256/*/done")):
        run_dir = done.parent
        benchmark, method = run_dir.parent.name[:-len("_256")], run_dir.name.replace("_tau0.95", "")
        if "_tau" in method or not (RELEASED / f"{benchmark}.jsonl.gz").is_file():
            continue
        samples, stats = load_run(run_dir)
        released = load_released(benchmark)
        ref = [released[i][method] for i in samples]
        same = sum(s["answer"] == r["answer"] for s, r in zip(samples.values(), ref))
        pairs = [(100 * statistics.fmean(s["correct"] for s in samples.values()),
                  100 * statistics.fmean(r["correct"] for r in ref)),
                 (statistics.fmean(s[0] for s in stats), statistics.fmean(r["steps"] for r in ref)),
                 (statistics.fmean(s[1] for s in stats), statistics.fmean(r["nfe"] for r in ref))]
        rows.append(f"| {benchmark} | {method} | {same}/{len(samples)} | "
                    + " | ".join(f"{a:.1f} / {b:.1f}" for a, b in pairs) + " |")
    if not rows:
        sys.exit(f"No finished runs with length 256 and tau 0.95 under {sys.argv[1]}")
    print("\nYours / released, on the same questions:\n")
    print("| Benchmark | Method | Identical answers | Acc | Steps | NFE |")
    print("|---|---|---:|---:|---:|---:|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
