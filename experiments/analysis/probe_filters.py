"""
What the selection filters of post_filters.py keep, before building anything (CPU only, about a minute):

  python experiments/analysis/probe_filters.py $NANOCHAT_BASE_DIR              # the arithmetic filters
  python experiments/analysis/probe_filters.py $NANOCHAT_BASE_DIR tinygsm      # the TinyGSM filters only (configs/data/sft_filtered_5.json)
  python experiments/analysis/probe_filters.py $NANOCHAT_BASE_DIR negative     # answers that end in a negative number (MetaMathQA, SmolTalk)
  python experiments/analysis/probe_filters.py $NANOCHAT_BASE_DIR code         # short Python functions for mbpp_easy (SmolTalk, Magicoder, MBPP)

SmolTalk and TinyGSM are read from their raw files, GSM8K and MetaMathQA from their built sources. It prints
counts and random examples of public dataset text, nothing else. The pipeline still removes duplicates and everything
that overlaps the evaluation suite, so a built source is a little smaller.
"""
import os
import re
import sys
import json
import random
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, where post_filters.py is
import post_filters as F

base = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NANOCHAT_BASE_DIR", Path.home() / ".cache" / "nanochat"))
rng = random.Random(0)


def one_line(text, limit):
    text = text.replace("\n", " / ")
    return text if len(text) <= limit else text[:limit * 2 // 3] + " ... " + text[-limit // 3:]


def show(title, rows, n, limit=230):
    print(f"-- {title} ({len(rows)}), {min(n, len(rows))} random examples:")
    for q, a in rng.sample(rows, min(n, len(rows))):
        print(f"   Q: {one_line(q, 120)} | A: {one_line(a, limit)}")


def smoltalk():
    import pyarrow.parquet as pq
    files = sorted((base / "task_data" / "HuggingFaceTB--smol-smoltalk" / "default" / "train").glob("*.parquet"))
    if not files:
        print("== smoltalk: no raw files under task_data/ (not downloaded here)")
        return
    n = single = any_turn = eval_turns = 0
    kept, other, sources, turns = [], [], Counter(), Counter()
    for path in files:
        pf = pq.ParquetFile(path)
        columns = [c for c in ("messages", "source") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                n += 1
                m = row["messages"]
                single += len(m) == 2
                questions = [x["content"] for x in m if x["role"] == "user"]
                eval_turns += sum(bool(F._EVAL_FORMAT.fullmatch(q)) for q in questions)
                any_turn += any(F.arith_question(q) for q in questions)
                if m[0]["role"] != "user" or not F.arith_question(m[0]["content"]):
                    continue
                pair = (m[0]["content"], m[1]["content"] + ("" if len(m) == 2 else "  || next: " + " | ".join(one_line(q, 70) for q in questions[1:4])))
                if F.smoltalk_arith(None, {"messages": m}):
                    kept.append(pair)
                    sources[row.get("source", "?")] += 1
                    turns[len(m) // 2] += 1
                else:
                    other.append(pair)
    print(f"== smoltalk: {n} conversations, {single} of one question and one answer")
    print(f"   conversations whose first question is made only of numbers and arithmetic words: {len(kept) + len(other)}; in any turn: {any_turn}; "
          f"user turns in the exact form of the evaluation's arithmetic problems: {eval_turns}")
    print(f"   smoltalk_arith keeps {len(kept)} ({len(set(q for q, _ in kept))} different questions), by source: {dict(sources.most_common())}, by number of turns: {dict(sorted(turns.items()))}")
    show("kept by smoltalk_arith (later questions after ||)", kept, 45, 330)
    show("left out: no equation, LaTeX, code or too long", other, 20)


def built(name, filters):
    path = base / "data" / "sft" / name / "train.jsonl"
    if not path.exists():
        print(f"== {name}: not built here")
        return
    n, kept, rows = 0, Counter(), {f: [] for f in filters}
    for line in open(path, encoding="utf-8"):
        record = json.loads(line)
        n += 1
        for f in filters:
            if getattr(F, f)(None, record):
                kept[f] += 1
                if len(rows[f]) < 20000:
                    a = record["messages"][1]["content"]
                    rows[f].append((record["messages"][0]["content"], a if isinstance(a, str) else "".join(
                        p["text"] if p["type"] == "text" else f"CALC[{p['text']}]" if p["type"] == "python" else f"->{p['text']} " for p in a)))
    print(f"== {name}: {n} training answers; kept by " + ", ".join(f"{f}: {kept[f]} ({100 * kept[f] / n:.1f}%)" for f in filters))
    for f in filters:
        show(f, rows[f], {"metamathqa_plain": 4, "gsm8k_one": 8, "metamathqa_one": 4, "metamathqa_negative": 30,
                              "python_function": 6, "python_function_loose": 0}.get(f, 22))


def word_operations(name):
    """How often an operation between two numbers is written as a word, with examples."""
    path = base / "data" / "sft" / name / "train.jsonl"
    if not path.exists():
        return
    found = {w: [] for w in ("plus", "minus", "times", "divided by", "multiplied by")}
    counts = Counter()
    for line in open(path, encoding="utf-8"):
        m = json.loads(line)["messages"]
        a = m[1]["content"] if isinstance(m[1]["content"], str) else "".join(p["text"] for p in m[1]["content"] if p["type"] != "python_output")
        for w in found:
            hit = re.search(rf"[^.\n]*\d\s+{w}\s+\$?\d[^.\n]*", a)
            if hit:
                counts[w] += 1
                if len(found[w]) < 5000:
                    found[w].append(hit.group().strip())
    print(f"== {name}: answers with an operation between two numbers in words: " + ", ".join(f"{w} {counts[w]}" for w in found))
    for w in found:
        for text in rng.sample(found[w], min(5, len(found[w]))):
            print(f"   {w}: {one_line(text, 170)}")


def tinygsm():
    import pyarrow.parquet as pq
    path = base / "task_data" / "TinyGSM--TinyGSM" / "00000.parquet"
    if not path.exists():
        print("== tinygsm: no raw file under task_data/ (not downloaded here)")
        return
    n, counts, rows = 0, Counter(), {"tinygsm_start": [], "tinygsm_start_got": [], "tinygsm_change": [], "tinygsm_easy": []}
    ops_seen, floor = Counter(), 0
    rows["start_sub"] = []  # what tinygsm_start already finds of the received kind
    prompt = "Write a Python function `solution()` that computes and returns the numerical answer to this problem.\n"
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["question", "code"]):
        for row in batch.to_pylist():
            n += 1
            code = row["code"].replace("simple_math_problem", "solution").strip()
            record = {"messages": [{"role": "user", "content": prompt + row["question"]}, {"role": "assistant", "content": f"```python\n{code}\n```"}]}
            body = re.sub(r'(\"\"\"|\'\'\').*?\1', "", code, count=1, flags=re.DOTALL)  # without the docstring
            body = "; ".join(l.strip() for l in body.split("\n")[1:] if l.strip() and not l.strip().startswith("#"))
            for f in [k for k in rows if k != "start_sub"]:
                if getattr(F, f)(None, record):
                    counts[f] += 1
                    if len(rows[f]) < 20000:
                        rows[f].append((row["question"], body))
                    if f == "tinygsm_start":
                        ops_seen[F._tinygsm(record)[1][0]] += 1
                        if F._tinygsm(record)[1][0] == "Sub":
                            rows["start_sub"].append((row["question"], body))
            if len(row["question"].split()) <= 40:
                question, ops = F._tinygsm(record)
                floor += ops == ["FloorDiv"]
    print(f"== tinygsm: {n} problems in the first shard; " + ", ".join(f"{f} keeps {counts[f]}" for f in rows if f != "start_sub") +
          f" ({dict(ops_seen)} for the start); short one-step problems with floor division, left out: {floor}")
    for f, examples in rows.items():
        show(f"{f} (solution without its docstring)", examples, {"tinygsm_easy": 4, "tinygsm_start_got": 40}.get(f, 12), 300)


def negative():
    """Catalog answers that end in a negative number, the form of 25 of the 200 arithmetic problems."""
    built("metamathqa", ["metamathqa_negative", "metamathqa_plain"])
    path = base / "data" / "sft" / "metamathqa" / "train.jsonl"
    if path.exists():
        both = sum(F.metamathqa_negative(None, r) and F.metamathqa_plain(None, r)
                   for r in (json.loads(line) for line in open(path, encoding="utf-8")))
        print(f"== metamathqa: negative final answer and plain arithmetic at once: {both}")
    import pyarrow.parquet as pq
    files = sorted((base / "task_data" / "HuggingFaceTB--smol-smoltalk" / "default" / "train").glob("*.parquet"))
    rows, n = [], 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["messages"]):
            for row in batch.to_pylist():
                n += 1
                m = row["messages"]
                if len(m) >= 2 and m[0]["role"] == "user" and F.arith_question(m[0]["content"]) and not F._EVAL_FORMAT.fullmatch(m[0]["content"]):
                    if re.search(r"(?<![\w-])-\s?\d", m[1]["content"]):
                        rows.append((m[0]["content"], m[1]["content"]))
    print(f"== smoltalk: {n} conversations; first question plain arithmetic and a negative number in the first answer: {len(rows)}")
    show("smoltalk, negative number in the answer", rows, 15, 300)


def code():
    """Short Python functions, the shape of mbpp_easy: SmolTalk from its raw files (with the source label of each
    conversation, which the pipeline's filters do not see), then the built Magicoder and MBPP sources."""
    import pyarrow.parquet as pq
    files = sorted((base / "task_data" / "HuggingFaceTB--smol-smoltalk" / "default" / "train").glob("*.parquet"))
    if not files:
        print("== smoltalk: no raw files under task_data/ (not downloaded here)")
    else:
        n, sources, strict_by, loose_by, lines_by, chars, tested, kept = 0, Counter(), Counter(), Counter(), Counter(), [], 0, []
        for path in files:
            pf = pq.ParquetFile(path)
            columns = [c for c in ("messages", "source") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=4096, columns=columns):
                for row in batch.to_pylist():
                    n += 1
                    source = row.get("source") or "?"
                    sources[source] += 1
                    record = {"messages": row["messages"]}
                    if F.python_function_loose(None, record):
                        loose_by[source] += 1
                    if not F.python_function(None, record):
                        continue
                    strict_by[source] += 1
                    question, answer = row["messages"][0]["content"], row["messages"][1]["content"]
                    _, block = F._first_code_block(answer)
                    lines = len([line for line in block.splitlines() if line.strip()])
                    lines_by["1-3" if lines <= 3 else "4-6" if lines <= 6 else "7-10" if lines <= 10 else "11-25"] += 1
                    chars.append(len(answer))
                    tested += "assert" in answer
                    kept.append((question, block))
        print(f"== smoltalk: {n} conversations, by source: {dict(sources.most_common())}")
        print(f"   python_function keeps {len(kept)} ({len(set(q for q, _ in kept))} different questions), by source: {dict(strict_by.most_common())}")
        print(f"   python_function_loose keeps {sum(loose_by.values())}, by source: {dict(loose_by.most_common())}")
        if kept:
            chars.sort()
            print(f"   kept: code lines {dict(sorted(lines_by.items()))}; answer length median {chars[len(chars) // 2]} characters, "
                  f"90% under {chars[len(chars) * 9 // 10]}; answers with an assert (tests shown): {tested}")
        show("kept by python_function: question | the code of its answer", kept, 15, 300)
    built("magicoder", ["python_function", "python_function_loose"])
    built("mbpp", ["python_function", "python_function_loose"])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "tinygsm":
        tinygsm()
        sys.exit()
    if len(sys.argv) > 2 and sys.argv[2] == "negative":
        negative()
        sys.exit()
    if len(sys.argv) > 2 and sys.argv[2] == "code":
        code()
        sys.exit()
    if len(sys.argv) > 2:
        sys.exit(f"== probe_filters: unknown mode {sys.argv[2]!r} (tinygsm, negative or code; none for the arithmetic filters)")
    smoltalk()
    built("gsm8k", ["gsm8k_one"])
    built("metamathqa", ["metamathqa_plain", "metamathqa_one", "metamathqa_numbers", "metamathqa_words"])
    word_operations("gsm8k")
    word_operations("metamathqa")
