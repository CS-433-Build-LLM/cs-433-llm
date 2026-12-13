"""Arithmetic answers by the sign of the reference, per model, from the per-problem files of experiments/analysis/error_analysis.py.

  python experiments/analysis/arith_signs.py analysis/*.jsonl [more files ...]

25 of the 200 arithmetic problems have a negative answer ("What is 8 minus 42?"). For those it shows how often the model
was right, how often a calculator result held the right (negative) value, and how often the final answer was its
absolute value instead (the model "takes the absolute value" or swaps the numbers).
"""
import json
import sys
from pathlib import Path


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


print(f"{'model':40s} {'negative: right':>16s} {'calc had it':>12s} {'answered |ref|':>15s}   {'positive: right':>16s}")
for path in sys.argv[1:]:
    try:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    except (OSError, ValueError) as e:
        print(f"{Path(path).name[:40]:40s} (not read: {type(e).__name__})")
        continue
    ar = [r for r in rows if r.get("subset") == "arithmetic"]
    neg = [r for r in ar if (num(r["reference"]) or 0) < 0]
    pos = [r for r in ar if (num(r["reference"]) or 0) >= 0]
    if not ar:
        continue
    had = sum(any(num(v) == num(r["reference"]) for v in r.get("calculator_results", [])) for r in neg)
    absval = sum(num(r.get("extracted")) == -num(r["reference"]) for r in neg)
    right = lambda rs: f"{sum(r['correct'] for r in rs)}/{len(rs)}"
    print(f"{Path(path).stem[:40]:40s} {right(neg):>16s} {had:>12d} {absval:>15d}   {right(pos):>16s}")
