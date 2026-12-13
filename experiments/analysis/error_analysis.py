"""
Error analysis on the evaluation suite. It generates exactly like scripts/evaluate.py (same model loading, official
solver settings, sharding and batches, so the score matches the official one), keeps every raw completion, and sorts
the problems into outcome types per subset:
  math  final-answer format, cut-off generations, calculator use, and whether a calculator result held the answer
  code  missing or cut-off code, syntax errors, missing entry point, exception types, failed tests, timeouts
It prints a short summary (also saved to --summary) and writes one json line per problem, with the raw completion,
to --out. Run it from the repository root:

  torchrun --standalone --nproc_per_node=4 experiments/analysis/error_analysis.py --model sft:d12_baseline \
      --out analysis/d12_baseline.jsonl --summary results/errors-d12_baseline.txt
"""
import os
import re
import sys
import json
import random
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd())  # the repository root, for the imports below

import torch
import torch.distributed as dist

from nanochat.common import compute_init, compute_cleanup, print0, get_dist_info, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.compute import INFERENCE_TOKENS_PER_PROBLEM
from nanochat.execution import execute_code
from nanochat.inference import MeteredLM, load_solver_class, item_seed
from tasks.eval_suite import (load_suite, public_view, score_item, aggregate_scores, extract_math_answer,
                              math_answers_match, build_program, CODE_TIMEOUT_SECONDS, CODE_MEMORY_BYTES)
from scripts.evaluate import OFFICIAL_CONFIG, SOLVER

CLOSED_FENCE = re.compile(r"```(?:python|py)?[^\n]*\n.*?```", re.DOTALL)


def segments(ids, start, end):
    """Token runs between start and end tokens (calculator calls or their results)."""
    out, cur = [], None
    for t in ids:
        if t == start:
            cur = []
        elif t == end and cur is not None:
            out.append(cur)
            cur = None
        elif cur is not None:
            cur.append(t)
    return out


def generate(lm, solver, items):
    """The raw completions behind solver.solve_batch(items), and the solver's outputs for them."""
    prompts = [lm.render_chat(item["question"]) for item in items]
    rows = max(1, solver.max_batch_rows // solver.num_samples)
    completions = []
    for b in range(0, len(items), rows):
        completions.extend(lm.generate_many(
            prompts[b:b + rows], keys=[item["id"] for item in items[b:b + rows]], num_samples=solver.num_samples,
            max_tokens=solver.max_new_tokens, temperature=solver.temperature, top_k=solver.top_k,
            seeds=[item_seed(item["id"]) for item in items[b:b + rows]]))
    texts = [[lm.decode(c) for c in comps] for comps in completions]
    # the solver only ever sees the public fields, as in scripts/evaluate.py
    outputs = [solver.aggregate_math(t) if item["family"] == "math" else solver.select_code(public_view(item), t)
               for item, t in zip(items, texts)]
    return completions, texts, ["" if o is None else str(o) for o in outputs]


def math_outcome(item, text, cut_off, over):
    if over:
        return "over the token allowance"
    if extract_math_answer(text) is None:
        return "cut off, no number" if cut_off else "no number at all"
    if "####" not in text:
        return "cut off before '####'" if cut_off else "no '####' marker"
    return "wrong answer after '####'"


def code_outcome(item, text, program, cut_off, over):
    if over:
        return "over the token allowance"
    if not program.strip():
        return "no code"
    if cut_off and not CLOSED_FENCE.search(text):
        return "cut off at 512 tokens"
    try:
        compile(program, "<solution>", "exec")
    except SyntaxError:
        return "syntax error" if "```" in text else "syntax error (no code block)"
    if not re.search(rf"\bdef\s+{re.escape(item['entry_point'])}\s*\(", program):
        return f"no {item['entry_point']}() defined"
    result = execute_code(build_program(item, program, item["test"]), timeout=CODE_TIMEOUT_SECONDS,
                          maximum_memory_bytes=CODE_MEMORY_BYTES)
    if result.success:
        return "passes when rerun"
    if result.timeout:
        return "timeout"
    lines = [l.strip() for l in (result.stderr or "").splitlines() if l.strip()]
    match = re.match(r"([A-Za-z_][\w.]*)", lines[-1]) if lines else None
    kind = match.group(1) if match else "unknown"
    return "a test failed (wrong result)" if kind == "AssertionError" else f"exception: {kind}"


def analyze_batch(lm, solver, batch, special):
    lm.reset()
    completions, texts, outputs = generate(lm, solver, batch)
    unkeyed_tokens = lm.tokens  # as in scripts/evaluate.py: unkeyed tokens count for every problem of the batch
    records = []
    for item, comps, ts, output in zip(batch, completions, texts, outputs):
        ids, text = comps[0], ts[0]
        tokens = unkeyed_tokens + lm.tokens_by_key.get(item["id"], 0)
        over = tokens > INFERENCE_TOKENS_PER_PROBLEM
        correct, extracted = score_item(item, output)
        correct = bool(correct) and not over
        cut_off = len(ids) >= solver.max_new_tokens
        calls = [lm.decode(s) for s in segments(ids, special["python_start"], special["python_end"])]
        results = [lm.decode(s) for s in segments(ids, special["output_start"], special["output_end"])]
        records.append({"id": item["id"], "family": item["family"], "subset": item["subset"], "correct": correct,
                        "extracted": extracted, "tokens": tokens, "generated": len(ids), "cut_off": cut_off,
                        "over": over, "calculator_calls": calls, "calculator_results": results, "text": text,
                        "_item": item, "_output": output})
    with ThreadPoolExecutor(max_workers=8) as pool:  # code tests run in subprocesses
        outcomes = list(pool.map(lambda r: "correct" if r["correct"] else (
            math_outcome(r["_item"], r["text"], r["cut_off"], r["over"]) if r["family"] == "math" else
            code_outcome(r["_item"], r["text"], r["_output"], r["cut_off"], r["over"])), records))
    for r, outcome in zip(records, outcomes):
        item = r.pop("_item")
        r.pop("_output")
        r["outcome"] = outcome
        if r["family"] == "math":
            r["reference"] = item["answer"]
            r["calculator_had_answer"] = any(math_answers_match(x, item["answer"]) for x in r["calculator_results"])
    return records


def one_line(text, limit):
    text = text.replace("\n", "⏎ ")
    return text if len(text) <= limit else text[:limit // 2] + " … " + text[-limit // 2:]


def summarize(records, model, examples, limit):
    lines = []
    score = aggregate_scores(records)
    lines.append(f"== error analysis of {model}: score {100 * score['final_score']:.2f} on {len(records)} problems "
                 f"(should equal scripts/evaluate.py's score for the same model on the same GPUs)")
    by_subset = defaultdict(list)
    for r in records:
        by_subset[f"{r['family']}/{r['subset']}"].append(r)
    for name in sorted(by_subset):
        rs = by_subset[name]
        n = len(rs)
        counts = Counter(r["outcome"] for r in rs)
        cut = sum(r["cut_off"] for r in rs)
        lines.append(f"{name} ({n} problems): correct {counts['correct']} ({100 * counts['correct'] / n:.1f}%), "
                     f"cut off at 512 tokens {cut}, median length {sorted(r['generated'] for r in rs)[n // 2]} tokens")
        lines.append("   outcomes: " + " · ".join(f"{k} {v}" for k, v in counts.most_common()))
        if rs[0]["family"] == "math":
            used = [r for r in rs if r["calculator_calls"]]
            wrong = [r for r in rs if not r["correct"]]
            had = sum(r["calculator_had_answer"] for r in wrong)
            calls = sum(len(r["calculator_calls"]) for r in rs)
            lines.append(f"   calculator: used in {len(used)} of {n} problems ({calls} calls); correct when used "
                         f"{sum(r['correct'] for r in used)}/{len(used)}, when not used "
                         f"{sum(r['correct'] for r in rs if not r['calculator_calls'])}/{n - len(used)}; "
                         f"in {had} wrong answers a calculator result was the right answer")
    lines.append(f"examples (up to {examples} per outcome type, completions shortened to {limit} characters):")
    for name in sorted(by_subset):
        shown = Counter()
        for r in by_subset[name]:
            if r["outcome"] == "correct" or shown[r["outcome"]] >= examples:
                continue
            shown[r["outcome"]] += 1
            ref = f" · reference {r['reference']} · extracted {r['extracted']}" if r["family"] == "math" else ""
            lines.append(f"   {name} · {r['outcome']}{ref}: {one_line(r['text'], limit)}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Error analysis with the official solver settings")
    parser.add_argument("--model", required=True, help="model spec, e.g. sft:d12_baseline")
    parser.add_argument("--suite", default="data/val", help="evaluation suite directory")
    parser.add_argument("--families", default="math,code")
    parser.add_argument("--max-problems", type=int, default=-1, help="a random subset of this many problems, chosen like scripts/evaluate.py")
    parser.add_argument("--batch-size", type=int, default=256, help="the same as scripts/evaluate.py, for identical results")
    parser.add_argument("--out", default=None, help="one json line per problem, with the raw completion")
    parser.add_argument("--summary", default=None, help="also write the summary here")
    parser.add_argument("--examples", type=int, default=1, help="examples shown per outcome type and subset")
    parser.add_argument("--max-chars", type=int, default=220, help="length of each example")
    args = parser.parse_args()

    device_type = autodetect_device_type()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    model, tokenizer, meta = load_model_spec(args.model, device, phase="eval")
    lm = MeteredLM(model, tokenizer)
    solver = load_solver_class(SOLVER)({"policy": lm}, OFFICIAL_CONFIG)
    special = {k: tokenizer.encode_special(f"<|{k}|>") for k in ("python_start", "python_end", "output_start", "output_end")}

    items = load_suite(args.suite, families=tuple(args.families.split(",")))
    if 0 < args.max_problems < len(items):
        items = random.Random(0).sample(items, args.max_problems)
    mine = items[ddp_rank::ddp_world_size]  # the same sharding and batches as scripts/evaluate.py
    records = []
    with torch.inference_mode():
        for b in range(0, len(mine), args.batch_size):
            records.extend(analyze_batch(lm, solver, mine[b:b + args.batch_size], special))
    if ddp:
        gathered = [None] * ddp_world_size
        dist.all_gather_object(gathered, records)
        records = [r for part in gathered for r in part]
    if ddp_rank == 0:
        text = summarize(records, args.model, args.examples, args.max_chars)
        print(text)
        for path, content in ((args.summary, text + "\n"), (args.out, "".join(json.dumps(r) + "\n" for r in records))):
            if path:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
    compute_cleanup()


if __name__ == "__main__":
    main()
