"""Code RL or math only, from a test job: the same SFT models RL'd with code tokens (TEST_JOB) and without (BASE_JOBS).

  python experiments/code_or_math.py TEST_JOB BASE_JOB[,BASE_JOB...] CODE_TOKENS      prints CODE_TOKENS or 0

Each finished RL run of TEST_JOB (TEST_JOB-SFT_TAG-MATH_TOKENS: its error analysis exists, so it ran to the end) is
paired with the run of the same SFT_TAG-MATH_TOKENS in a BASE job, which had no code tokens. Both are scored at their
last saved checkpoint. Prints CODE_TOKENS when there are 2+ pairs, the mean difference (with code minus without) is
above 0 and no run with code scored below 45 (an RL collapse); otherwise 0. The pairs go to stderr ("== pair ...").
"""
import glob
import json
import os
import re
import statistics
import sys

RESULTS = os.environ.get("RESULTS_DIR", "results")  # the evaluation results of every run (run from the repository root)
SHORT = {"math/arithmetic": "arith", "math/gsm8k_easy": "gsm8k", "code/python_math": "pymath", "code/mbpp_easy": "mbpp"}


def finals(job):
    """{SFT_TAG-MATH_TOKENS: (last step, score, subsets)} for the finished RL runs of a job."""
    results = RESULTS
    out = {}
    for path in glob.glob(os.path.join(results, f"{job}-*-step*.json")):
        m = re.fullmatch(rf"{re.escape(job)}-(.+-\d+e\d+)-step(\d+)\.json", os.path.basename(path))
        if not m or not os.path.exists(os.path.join(results, f"errors-{job}-{m.group(1)}.txt")):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                s = json.load(f)["summary"]
            score = 100 * s["final_score"]
            subsets = {SHORT.get(k, k): 100 * v["accuracy"] for k, v in s.get("subsets", {}).items()}
        except (OSError, ValueError, KeyError, TypeError):
            continue
        step = int(m.group(2))
        if m.group(1) not in out or step > out[m.group(1)][0]:
            out[m.group(1)] = (step, score, subsets)
    return out


def show(r):
    return f"{r[1]:.2f} (" + " ".join(f"{k} {r[2][k]:.1f}" for k in ("arith", "gsm8k", "pymath", "mbpp") if k in r[2]) + ")"


test, bases, dose = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
with_code = finals(test)
without = {}
for base in bases:
    for name, r in finals(base).items():
        without.setdefault(name, r)
diffs = []
for name, r in sorted(with_code.items()):
    if name in without:
        diffs.append(r[1] - without[name][1])
        print(f"== pair {name}: with code {show(r)} vs without {show(without[name])}: {diffs[-1]:+.2f}", file=sys.stderr)
    else:
        print(f"== pair {name}: with code {show(r)}, no run without code to compare", file=sys.stderr)
low = [name for name, r in with_code.items() if r[1] < 45]
mean = statistics.mean(diffs) if diffs else 0.0
use = len(diffs) >= 2 and mean > 0 and not low
print(f"== code RL: {len(diffs)} pair(s), mean difference {mean:+.2f}" + (f", below 45: {', '.join(low)}" if low else "")
      + f" -> {dose + ' code tokens' if use else 'math only'}", file=sys.stderr)
print(dose if use else 0)
