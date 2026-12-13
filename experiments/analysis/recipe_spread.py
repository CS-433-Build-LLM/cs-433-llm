"""
How much the final recipe's score varies from run to run, from the official results (results/*.json) and the averages
files (experiments/configs/soups_*.txt). The submitted model is the best of many final models on the validation suite,
so its own score is optimistic; these numbers say what one more run of the recipe gives.

  python experiments/analysis/recipe_spread.py [TOKENS]     TOKENS: RL math tokens, comma-separated (default 4e7)

1. The recipe, by fine-tuning run: every G2+P4 fine-tuning run (variant gp4 of experiments/configs/sft_code_7.txt)
   whose W1311 average (the uniform average of its step 1311 and its final step) had RL with TOKENS math tokens and no
   code tokens. Each run's score is the mean of its RL draws; then the mean and standard deviation over runs.
2. The submitted model's average: its RL draws alone, for every token count (the part of the spread that RL adds).
3. Averaging: W1311 minus plain RL from the final fine-tuning step, paired by fine-tuning run.

An RL run counts once it finished, that is once its error analysis results/errors-<run>.txt exists (experiments/rl_run.sh
writes it at the end); its score is that of its last checkpoint. Copies of an average (one-ingredient lines of the
averages files) are draws of that average.
"""
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

RESULTS = os.environ.get("RESULTS_DIR", "results")  # the evaluation results of every run (run from the repository root)
PICK = "tok1-tok1-c3-r1-6e7"                         # the submitted model's RL run (results/README.md)
G2P4 = re.compile(r"(code7|code8|cand10|cand13|cand15)-gp4-r\d+")  # the fine-tuning runs of the final recipe
CODE_RL_JOBS = {"crl1"}                              # RL from G2+P4 runs with code tokens (experiments/README.md)


def averages():
    """Every average that a job of experiments/README.md made, named as soup_batch.sh names it (JOB-NAME), with its
    ingredients."""
    files = defaultdict(list)
    with open("experiments/README.md", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\| ([a-z0-9-]+) \| [0-9a-f]{7} \| `(.*)`", line)
            if m:
                for name in re.findall(r"soup_batch\.sh experiments/configs/(soups_\w+\.txt)", m.group(2)):
                    files[name].append(m.group(1))
    out = {}
    for name, jobs in files.items():
        with open(os.path.join("experiments", "configs", name), encoding="utf-8") as f:
            for line in f:
                parts = line.split("#")[0].split()       # name, reference, ingredient...
                if len(parts) >= 3:
                    out.update({f"{job}-{parts[0]}": parts[2:] for job in jobs})
    return out


def origin(tag, avg):
    """Follow copies back to the checkpoint they copy."""
    while tag in avg and len(avg[tag]) == 1 and ":" not in avg[tag][0] and avg[tag][0] != tag:
        tag = avg[tag][0]
    return tag


def finished_rl_runs():
    """(job, start, math tokens, score of the last checkpoint) of every RL run that finished."""
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "errors-*.txt"))):
        run = os.path.basename(path)[len("errors-"):-len(".txt")]
        m = re.fullmatch(r"([a-z0-9]+)-(.+)-(\de\d)", run)   # JOB-START-TOKENS (experiments/rl_series.sh)
        steps = sorted(glob.glob(os.path.join(RESULTS, glob.escape(run) + "-step*.json")))
        if m and steps:
            with open(steps[-1], encoding="utf-8") as f:
                runs.append((m.group(1), m.group(2), m.group(3), 100 * json.load(f)["summary"]["final_score"]))
    return runs


def summary(xs):
    sd = f", sd {st.stdev(xs):.2f}" if len(xs) > 1 else ""
    return f"n {len(xs)}, mean {st.mean(xs):.2f}{sd}, min {min(xs):.2f}, max {max(xs):.2f}"


def main(tokens):
    avg = averages()
    w1311 = {name: ing[1] for name, ing in avg.items()
             if len(ing) == 2 and ing[0] == ing[1] + ":1311" and G2P4.fullmatch(ing[1])}
    pick_avg = origin(PICK.split("-", 1)[1].rsplit("-", 1)[0], avg)
    recipe, plain, pick = defaultdict(list), defaultdict(list), defaultdict(list)
    for job, start, tok, score in finished_rl_runs():
        if job in CODE_RL_JOBS:
            continue
        start = origin(start, avg)
        if start == pick_avg:
            pick[tok].append(score)
        if tok not in tokens:
            continue
        if start in w1311:
            recipe[w1311[start]].append(score)
        elif G2P4.fullmatch(start):
            plain[start].append(score)

    label = "/".join(tokens)
    print(f"1. The recipe (G2+P4 fine-tuning, W1311 average, RL {label} math tokens), by fine-tuning run "
          f"({sum(map(len, recipe.values()))} RL draws in all):")
    print(f"   {summary([st.mean(x) for x in recipe.values()])}")
    for run, xs in sorted(recipe.items(), key=lambda kv: -st.mean(kv[1])):
        print(f"   {run:16} {st.mean(xs):6.2f}  ({len(xs)} draw{'s' if len(xs) > 1 else ''}: "
              f"{' '.join(f'{x:.2f}' for x in xs)})")
    print(f"2. RL draws from the submitted model's average {pick_avg} ({' + '.join(avg[pick_avg])}):")
    for tok, xs in sorted(pick.items()):
        print(f"   RL {tok}: {summary(xs)}")
    pairs = [(run, st.mean(recipe[run]) - st.mean(xs)) for run, xs in sorted(plain.items()) if run in recipe]
    if pairs:
        d = [x for _, x in pairs]
        se = f", se {st.stdev(d) / len(d) ** 0.5:.2f}" if len(d) > 1 else ""
        print(f"3. W1311 minus plain RL ({label}), paired by fine-tuning run: n {len(d)}, mean {st.mean(d):+.2f}{se}, "
              f"positive in {sum(x > 0 for x in d)}")
        for run, x in pairs:
            print(f"   {run:16} {x:+6.2f}")


if __name__ == "__main__":
    main((sys.argv[1] if len(sys.argv) > 1 else "4e7").split(","))
