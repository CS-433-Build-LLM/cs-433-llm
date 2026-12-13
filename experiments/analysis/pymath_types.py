"""python_math accuracy by problem type, per version of a study, from the per-problem files of experiments/analysis/error_analysis.py.

  python experiments/analysis/pymath_types.py analysis/code1-*.jsonl      (from the repository root, which has data/val)

The types are the classic ones of one-step word problems: what is unknown is the result, the change, the start or the
number of groups. The reference column is d14-mathcode + tg2b256 over 8 runs (2026-12-02).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REFERENCE = {"change unknown, taken (A - B)": 50.8, "start unknown, taken (A + B)": 52.6, "number of groups (A / B)": 27.5,
             "start unknown, received (B - A)": 80.0, "result unknown, received (A + B)": 84.4, "slices, start unknown (B / A)": 66.1,
             "share (A / B)": 89.7, "change unknown, received (B - A)": 88.9, "other wording": 92.9,
             "result unknown, taken (A - B)": 98.9, "slices (A x B)": 98.4}


def kind(question):
    q = question.lower()
    some = re.search(r"\b(?:had|has) some\b", q)
    if "slice" in q or re.search(r"each .* into", q):
        return "slices, start unknown (B / A)" if some else "slices (A x B)"
    if re.search(r"among|evenly|each .* get|equally", q):
        return "number of groups (A / B)" if "some friends" in q else "share (A / B)"
    if some and "now" in q:
        return "start unknown, taken (A + B)" if re.search(r"took|lost|gave away", q) else "start unknown, received (B - A)"
    if re.search(r"some more|him some|her some", q) and "now" in q:
        return "change unknown, received (B - A)"
    if re.search(r"\bsome\b", q) and "now" in q:
        return "change unknown, taken (A - B)"
    if re.search(r"took|lost|from him|from her|left", q):
        return "result unknown, taken (A - B)"
    if re.search(r"gave|more", q):
        return "result unknown, received (A + B)"
    return "other wording"


items = {}
for line in open("data/val/code_val.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["subset"] == "python_math":
        items[r["id"]] = kind(r["question"].split("\n", 1)[-1])
counts = Counter(items.values())
groups = defaultdict(list)
for path in sys.argv[1:]:
    right = defaultdict(int)
    total = 0
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("id") in items:
            right[items[r["id"]]] += bool(r["correct"])
            total += bool(r["correct"])
    groups[re.sub(r"-r\d+$", "", Path(path).stem)].append((right, total))
if not groups:
    sys.exit("no files given")
print(f"python_math accuracy in % by problem type ({len(items)} problems); mean over the runs of each version")
names = list(groups)
print(f"{'type':36s} {'n':>3s} {'reference':>10s} " + " ".join(f"{n[-14:]:>14s}" for n in names))
for k in sorted(counts, key=lambda k: (100 - REFERENCE.get(k, 100)) * counts[k], reverse=True):
    print(f"{k:36s} {counts[k]:3d} {REFERENCE.get(k, float('nan')):10.1f} " + " ".join(
        f"{100 * sum(r[k] for r, _ in groups[n]) / (len(groups[n]) * counts[k]):14.1f}" for n in names))
print(f"{'all of python_math':36s} {len(items):3d} {77.1:10.1f} " + " ".join(
    f"{100 * sum(t for _, t in groups[n]) / (len(groups[n]) * len(items)):14.1f}" for n in names))
print(f"{'runs':36s} {'':3s} {8:10d} " + " ".join(f"{len(groups[n]):14d}" for n in names))
