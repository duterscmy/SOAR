#!/usr/bin/env python3
"""Score Dream's HumanEval completions after extracting the target function.

Dream does not stop after the function body, so the raw lm-eval score is too
low. This keeps the longest valid program, reduces it to the entry point and
its dependencies (tools/sanitize.py, from the Dream repository) and reruns the
tests. Writes <run_dir>/rescored.json, which tools/summarize.py prefers.

Usage: python tools/rescore_humaneval.py <run_dir>
"""

import json
import os
import sys
from pathlib import Path

os.environ["HF_ALLOW_CODE_EVAL"] = "1"

import evaluate

from sanitize import sanitize


def main():
    run_dir = Path(sys.argv[1])
    files = sorted(run_dir.glob("**/samples_humaneval_*.jsonl"))
    if not files:
        sys.exit(f"No HumanEval samples under {run_dir}")
    samples = [json.loads(line) for line in files[-1].open()]

    predictions = []
    for sample in samples:
        answer = sample["resps"][0][0].split("```python\n", 1)[-1].split("```")[0]
        predictions.append([sanitize(sample["doc"]["prompt"] + "\n" + answer, sample["doc"]["entry_point"])])
    scores, _ = evaluate.load("code_eval").compute(
        references=[s["target"] for s in samples], predictions=predictions, k=[1])

    score = float(scores["pass@1"])
    (run_dir / "rescored.json").write_text(json.dumps({"pass@1": score, "samples": len(samples)}) + "\n")
    print(f"pass@1 after sanitizing: {100 * score:.2f} ({len(samples)} samples)")


if __name__ == "__main__":
    main()
