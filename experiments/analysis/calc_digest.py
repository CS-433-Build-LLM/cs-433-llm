"""
How models use the calculator, from the per-problem files of experiments/analysis/error_analysis.py (CPU only, a few seconds):

  python3 experiments/analysis/calc_digest.py [--examples N] analysis/calc1-*.jsonl
  python3 experiments/analysis/calc_digest.py --data $NANOCHAT_BASE_DIR/data/sft   # instead: how often the training data shows calls

Per model, on the arithmetic subset: accuracy and calculator use by problem type, where the right result appeared and
was then lost, and the most common ways the answers start. On gsm8k_easy: calculator calls against raw annotations
written as text ("<<3*4="). Then examples. It prints benchmark problems and model answers only.
"""
import re
import sys
import json
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict

TYPES = {"2da": "2-digit +", "2ds": "2-digit -", "2dm": "2-digit x", "3da": "3-digit +", "3ds": "3-digit -", "1dc": "1-digit, 2 steps"}


def same(a, b):
    try:
        return abs(float(str(a).replace(",", "")) - float(str(b).replace(",", ""))) <= 1e-6 * max(1.0, abs(float(str(b).replace(",", ""))))
    except ValueError:
        return False


def one_line(text, limit):
    text = re.sub(r"<\|output_start\|>(.*?)<\|output_end\|>", r"->\1 ", text.replace("<|python_start|>", "CALC[").replace("<|python_end|>", "]"))
    text = text.replace("\n", " / ")
    return text if len(text) <= limit else text[:limit * 2 // 3] + " ... " + text[-limit // 3:]


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0"


def arithmetic(rs):
    """What happened to the right result in each arithmetic answer."""
    stages = Counter()
    for r in rs:
        calls, results = r["calculator_calls"], r["calculator_results"]
        right = [same(x, r["reference"]) for x in results]
        if not calls:
            stages["no call, right" if r["correct"] else "no call, wrong"] += 1
        elif r["correct"]:
            stages["call, right answer"] += 1
        elif right and right[0]:
            stages["first call right, then lost" if len(results) > 1 else "first call right, only one call, answer still wrong"] += 1
        elif any(right):
            stages["a later call right, then lost"] += 1
        else:
            stages["calls, never the right result"] += 1
    return stages


def digest(path, n_examples, limit):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    ar = [r for r in rows if r["subset"] == "arithmetic"]
    gs = [r for r in rows if r["subset"] == "gsm8k_easy"]
    print(f"\n== {Path(path).stem}")
    by = defaultdict(list)
    for r in ar:
        by[r["id"].split("/")[1].split("-")[0]].append(r)
    print("arithmetic by type (right; used the calculator; the right result among its results):")
    for t in TYPES:
        rs = by.get(t, [])
        if rs:
            print(f"   {TYPES[t]:17s} {pct(sum(r['correct'] for r in rs), len(rs)):14s} used {pct(sum(bool(r['calculator_calls']) for r in rs), len(rs)):14s} "
                  f"had it {pct(sum(bool(r['calculator_had_answer']) for r in rs), len(rs))}")
    print("arithmetic outcomes: " + " · ".join(f"{k} {v}" for k, v in arithmetic(ar).most_common()))
    starts = defaultdict(lambda: [0, 0, 0])
    for r in ar:
        s = starts[" ".join(re.sub(r"\d+", "N", r["text"]).split()[:4])]
        s[0] += 1
        s[1] += r["correct"]
        s[2] += bool(r["calculator_calls"])
    print("arithmetic answers start with (times, right, used the calculator):")
    for k, (n, c, u) in sorted(starts.items(), key=lambda x: -x[1][0])[:14]:
        print(f"   {n:3d} {c:3d} {u:3d}  {k}")
    raw = [r for r in gs if "<<" in r["text"]]
    call = [r for r in gs if r["calculator_calls"]]
    neither = [r for r in gs if "<<" not in r["text"] and not r["calculator_calls"]]
    print(f"gsm8k_easy: calculator calls in {pct(len(call), len(gs))}, right {pct(sum(r['correct'] for r in call), len(call))} · raw <<...>> text in "
          f"{pct(len(raw), len(gs))}, right {pct(sum(r['correct'] for r in raw), len(raw))} · neither in {pct(len(neither), len(gs))}, "
          f"right {pct(sum(r['correct'] for r in neither), len(neither))}")
    if n_examples:
        rng = random.Random(0)
        for title, rs in (("arithmetic, wrong", [r for r in ar if not r["correct"]]), ("arithmetic, right", [r for r in ar if r["correct"]]),
                          ("gsm8k_easy, wrong", [r for r in gs if not r["correct"]])):
            k = n_examples if "wrong" in title else max(1, n_examples // 4)
            print(f"-- {title}:")
            for r in rng.sample(rs, min(k, len(rs))):
                q = f"{r['id']} " if r["subset"] == "arithmetic" else ""
                print(f"   [{q}reference {r['reference']}, read {r['extracted']}, {r['outcome']}] {one_line(r['text'], limit)}")


def data_probe(root):
    """Counts over the built SFT sources: calculator calls per GSM8K answer, raw annotations and equations in MetaMathQA."""
    for name in ("gsm8k", "metamathqa", "smoltalk"):
        path = Path(root) / name / "train.jsonl"
        if not path.exists():
            print(f"\n== {name}: not built here")
            continue
        n, calls, raw, eqs, kinds, plain = 0, Counter(), 0, Counter(), Counter(), []
        rng = random.Random(0)
        for line in open(path, encoding="utf-8"):
            m = json.loads(line)["messages"]
            q, a = m[0]["content"], m[1]["content"]
            n += 1
            if isinstance(a, list):
                calls[sum(p["type"] == "python" for p in a)] += 1
            elif name == "metamathqa":
                raw += "<<" in a
                backward = "unknown variable" in q.lower()
                kinds["backward" if backward else "forward"] += 1
                if not backward:
                    eqs[min(re.sub(r"<<[^<>]*>>?", "", a).count("="), 9)] += 1
            # questions about bare numbers, closest to the arithmetic subset
            if len(q) < 110 and re.match(r"\s*(what is|find|calculate|compute|how much is|what's)\b", q, re.I) and re.search(r"\d", q):
                plain.append((q, a if isinstance(a, str) else "".join(p["text"] for p in a if p["type"] == "text")))
        print(f"\n== {name}: {n} training answers")
        if calls:
            print("   calculator calls per answer: " + " ".join(f"{k}:{calls[k]}" for k in sorted(calls)))
        if name == "metamathqa":
            print(f"   {dict(kinds)}; with raw <<...>> text: {raw} ({100 * raw / n:.1f}%)")
            print("   equations per forward answer (raw annotations left out): " + " ".join(f"{k}{'+' if k == 9 else ''}:{eqs[k]}" for k in sorted(eqs)))
        print(f"   short questions that start with What is/Find/Calculate/... and have a number: {len(plain)}; examples:")
        for q, a in rng.sample(plain, min(12, len(plain))):
            print(f"   Q: {one_line(q, 110)} | A: {one_line(a, 160)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="per-problem files of experiments/analysis/error_analysis.py")
    ap.add_argument("--examples", type=int, default=0, help="wrong answers to show per subset and model")
    ap.add_argument("--max-chars", type=int, default=300, help="length of each example")
    ap.add_argument("--data", help="folder of the built SFT sources: print the training-data counts instead")
    args = ap.parse_args()
    if args.data:
        data_probe(args.data)
    for f in args.files:
        digest(f, args.examples, args.max_chars)
    if not args.files and not args.data:
        ap.error("no files given")
    sys.stdout.flush()
