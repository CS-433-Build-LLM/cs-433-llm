"""
Results table from evaluation results files (results/*.json written by scripts/evaluate.py). One line per run, or per
variant when runs are repeats (names ending in -r1, -r2, ...): the mean over repeats, then each repeat's score.
Scores are in %, sorted from best to worst.

  python experiments/analysis/results_table.py results/*.json
"""
import re
import sys
import json
from collections import defaultdict

SHORT = {"math/arithmetic": "arith", "math/gsm8k_easy": "gsm8k", "code/python_math": "pymath", "code/mbpp_easy": "mbpp"}
COLUMNS = ["score", "math", "code", "arith", "gsm8k", "pymath", "mbpp"]


def load(paths):
    rows = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        s = r.get("summary", {})
        if "final_score" not in s:
            continue
        values = {"score": s["final_score"], **s.get("families", {}),
                  **{SHORT.get(k, k): v["accuracy"] for k, v in s.get("subsets", {}).items()}}
        rows.append((path.rsplit("/", 1)[-1].rsplit(".json", 1)[0], values, r.get("budget", {}).get("fraction_of_budget")))
    return rows


def main(paths):
    rows = load(paths)
    if not rows:
        return
    groups = defaultdict(list)
    for name, values, budget in rows:
        groups[re.sub(r"-r\d+$", "", name)].append((values, budget))
    columns = [c for c in COLUMNS if any(c in v for runs in groups.values() for v, _ in runs)]
    width = max(len(k) for k in groups)
    print("  ".join([f"{'run':<{width}}", "n"] + [f"{c:>6}" for c in columns] + ["  each score", "  budget"]))
    spreads = []
    mean_score = lambda runs: sum(v["score"] for v, _ in runs) / len(runs)
    for key, runs in sorted(groups.items(), key=lambda kv: -mean_score(kv[1])):
        mean = {c: sum(v.get(c, 0.0) for v, _ in runs) / len(runs) for c in columns}
        scores = [v["score"] for v, _ in runs]
        if len(runs) > 1:
            spreads.append(max(scores) - min(scores))
        budget = runs[0][1]
        print("  ".join([f"{key:<{width}}", f"{len(runs)}"] + [f"{100 * mean[c]:6.2f}" for c in columns]
                        + ["  " + " ".join(f"{100 * x:.2f}" for x in scores),
                           f"  {100 * budget:.1f}% of B" if budget is not None else ""]))
    if spreads:
        print(f"repeats of a variant differ by {100 * sum(spreads) / len(spreads):.2f} points on average "
              f"(at most {100 * max(spreads):.2f}): smaller differences between variants are noise")


if __name__ == "__main__":
    main(sys.argv[1:])
