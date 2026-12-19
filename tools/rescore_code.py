#!/usr/bin/env python3
"""Score HumanEval or MBPP completions after extracting the target function.

Used where the raw lm-eval score measures the output format, not the code:
Dream does not stop after the HumanEval function body, and with a zero-shot
prompt LLaDA-Instruct wraps MBPP answers in Markdown and text instead of ending
them with [DONE]. This takes the first code block that defines a function, keeps
the longest valid program, reduces it to the tested function and its
dependencies (tools/sanitize.py, from the Dream repository) and reruns the
tests. Writes <run_dir>/rescored.json, which tools/summarize.py prefers.

Usage: python tools/rescore_code.py <run_dir>
"""

import ast
import json
import os
import re
import sys
from pathlib import Path

os.environ["HF_ALLOW_CODE_EVAL"] = "1"

import evaluate

from sanitize import sanitize


def first_code_block(text):
    """First part between Markdown fences that defines a function. The opening
    fence may be missing, so the text before the first fence counts as well."""
    parts = [re.sub(r"^(?:python)?[ \t]*\n", "", part) for part in text.split("```")]
    return next((part for part in parts if re.search(r"^def\s", part, flags=re.M)), text)


def extract(sample):
    doc, answer = sample["doc"], sample["resps"][0][0]
    if "entry_point" in doc:         # HumanEval
        return sanitize(doc["prompt"] + "\n" + answer.split("```python\n", 1)[-1].split("```")[0], doc["entry_point"])
    # MBPP: the tested function is the one that the tests call and the answer defines.
    answer = first_code_block(answer)
    called = [node.func.id for node in ast.walk(ast.parse(sample["target"]))
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    defined = set(re.findall(r"^def\s+(\w+)", answer, flags=re.M))
    entry_point = next((name for name in called if name in defined), None)
    return sanitize(answer, entry_point) if entry_point else answer


def main():
    run_dir = Path(sys.argv[1])
    files = sorted(run_dir.glob("**/samples_humaneval_*.jsonl")) or sorted(run_dir.glob("**/samples_mbpp_*.jsonl"))
    if not files:
        sys.exit(f"No HumanEval or MBPP samples under {run_dir}")
    samples = [json.loads(line) for line in files[-1].open()]

    # One worker: recent filelock versions refuse to fork from several threads at once.
    scores, details = evaluate.load("code_eval").compute(
        references=[s["target"] for s in samples], predictions=[[extract(s)] for s in samples],
        k=[1], num_workers=1)

    score = float(scores["pass@1"])
    passed = [s["doc_id"] for i, s in enumerate(samples) if details[i][0][1]["passed"]]
    (run_dir / "rescored.json").write_text(
        json.dumps({"pass@1": score, "samples": len(samples), "passed": passed}) + "\n")
    print(f"pass@1 after extracting the code: {100 * score:.2f} ({len(samples)} samples)")


if __name__ == "__main__":
    main()
