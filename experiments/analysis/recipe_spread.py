"""
How much the final recipe's score varies from run to run, from the official results (results/*.json) and the averages
files (experiments/configs/soups_*.txt). The submitted model is the best of many final models on the validation suite,
so its own score is optimistic; these numbers say what one more run of the recipe gives.

  python experiments/analysis/recipe_spread.py [--draws first|mean] [TOKENS]

TOKENS: RL math tokens, comma-separated (default 4e7). --draws: which score of a fine-tuning run leads (default first);
both are printed.

1. The recipe, by fine-tuning run: every G2+P4 fine-tuning run (variant gp4 of experiments/configs/sft_code_7.txt)
   whose W1311 average (the uniform average of its step 1311 and its final step) had RL with TOKENS math tokens and no
   code tokens; then the mean and standard deviation over runs. A run is scored by its first RL draw or by the mean of
   its draws. The first draw is the unbiased one for what the runner does (one fine-tuning run, its average, one RL
   run): extra draws went only to averages whose first draw was high (a selection on the outcome), so the mean of the
   draws pulls only high scores toward their run's mean, which lowers the mean over runs and narrows the spread.
2. The submitted model's average: its RL draws alone, for every token count (the part of the spread that RL adds),
   and without its first draw, the one that got this average its repeats.
3. Averaging: W1311 minus plain RL from the final fine-tuning step, paired by fine-tuning run, with both scores.

An RL run counts once it finished, that is once its error analysis results/errors-<run>.txt exists (experiments/rl_run.sh
writes it at the end); its score is that of its last checkpoint. Copies of an average (one-ingredient lines of the
averages files) are draws of that average. Draws are taken in the order the jobs ran: the order of the jobs table of
experiments/README.md (for the jobs counted here, the order they ran), then the order of the runs in a job's command.
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

RESULTS = os.environ.get("RESULTS_DIR", "results")  # the evaluation results of every run (run from the repository root)
PICK = "tok1-tok1-c3-r1-6e7"                         # the submitted model's RL run (results/README.md)
G2P4 = re.compile(r"(code7|code8|cand10|cand13|cand15)-gp4-r\d+")  # the fine-tuning runs of the final recipe
CODE_RL_JOBS = {"crl1"}                              # RL from G2+P4 runs with code tokens (experiments/README.md)
SCORES = {"first": "the first draw of each run", "mean": "the mean of each run's draws"}


def jobs():
    """The jobs table of experiments/README.md: {job: command}, in the order of the table."""
    out = {}
    with open("experiments/README.md", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\| ([a-z0-9-]+) \| [0-9a-f]{7} \| `(.*)`", line)
            if m:
                out.setdefault(m.group(1), m.group(2))
    return out


def averages(table):
    """Every average that a job made, named as soup_batch.sh names it (JOB-NAME), with its ingredients."""
    files = defaultdict(list)
    for job, command in table.items():
        for name in re.findall(r"soup_batch\.sh experiments/configs/(soups_\w+\.txt)", command):
            files[name].append(job)
    out = {}
    for name, names in files.items():
        with open(os.path.join("experiments", "configs", name), encoding="utf-8") as f:
            for line in f:
                parts = line.split("#")[0].split()       # name, reference, ingredient...
                if len(parts) >= 3:
                    out.update({f"{job}-{parts[0]}": parts[2:] for job in names})
    return out


def origin(tag, avg):
    """Follow copies back to the checkpoint they copy."""
    while tag in avg and len(avg[tag]) == 1 and ":" not in avg[tag][0] and avg[tag][0] != tag:
        tag = avg[tag][0]
    return tag


def finished_rl_runs(table):
    """(job, start, math tokens, score of the last checkpoint) of every RL run that finished, in the order they ran."""
    order = {job: i for i, job in enumerate(table)}
    runs = []
    for path in glob.glob(os.path.join(RESULTS, "errors-*.txt")):
        run = os.path.basename(path)[len("errors-"):-len(".txt")]
        m = re.fullmatch(r"([a-z0-9]+)-(.+)-(\de\d)", run)   # JOB-START-TOKENS (experiments/rl_series.sh)
        steps = sorted(glob.glob(os.path.join(RESULTS, glob.escape(run) + "-step*.json")))
        if m and steps:
            job, start, tok = m.groups()
            with open(steps[-1], encoding="utf-8") as f:
                score = 100 * json.load(f)["summary"]["final_score"]
            place = table.get(job, "").find(f"{start}:{tok}")  # -1 for starts a job chose itself (rl_top.sh ...)
            runs.append(((order.get(job, len(order)), place, start), job, start, tok, score))
    return [r[1:] for r in sorted(runs)]


def summary(xs):
    sd = f", sd {st.stdev(xs):.2f}" if len(xs) > 1 else ""
    return f"n {len(xs)}, mean {st.mean(xs):.2f}{sd}, min {min(xs):.2f}, max {max(xs):.2f}"


def paired(diffs):
    se = f", se {st.stdev(diffs) / len(diffs) ** 0.5:.2f}" if len(diffs) > 1 else ""
    return f"n {len(diffs)}, mean {st.mean(diffs):+.2f}{se}, positive in {sum(x > 0 for x in diffs)}"


def main(tokens, lead):
    table = jobs()
    avg = averages(table)
    w1311 = {name: ing[1] for name, ing in avg.items()
             if len(ing) == 2 and ing[0] == ing[1] + ":1311" and G2P4.fullmatch(ing[1])}
    pick_avg = origin(PICK.split("-", 1)[1].rsplit("-", 1)[0], avg)
    recipe, plain, pick = defaultdict(list), defaultdict(list), []
    for job, start, tok, score in finished_rl_runs(table):   # in the order they ran
        if job in CODE_RL_JOBS:
            continue
        start = origin(start, avg)
        if start == pick_avg:
            pick.append((tok, score))
        if tok not in tokens:
            continue
        if start in w1311:
            recipe[w1311[start]].append(score)
        elif G2P4.fullmatch(start):
            plain[start].append(score)

    score = {"first": lambda xs: xs[0], "mean": st.mean}
    other = "mean" if lead == "first" else "first"
    label = "/".join(tokens)
    print(f"1. The recipe (G2+P4 fine-tuning, W1311 average, RL {label} math tokens), by fine-tuning run "
          f"({sum(map(len, recipe.values()))} RL draws in all):")
    for way in (lead, other):
        print(f"   {'scored by' if way == lead else 'for comparison, scored by'} {SCORES[way]}: "
              f"{summary([score[way](xs) for xs in recipe.values()])}")
    print(f"   {'run':16} {'first':>6} {'mean':>6}  draws, in the order they ran")
    for run, xs in sorted(recipe.items(), key=lambda kv: -score[lead](kv[1])):
        print(f"   {run:16} {xs[0]:6.2f} {st.mean(xs):6.2f}  {' '.join(f'{x:.2f}' for x in xs)}")

    print(f"2. RL draws from the submitted model's average {pick_avg} ({' + '.join(avg[pick_avg])}):")
    for tok in sorted({t for t, _ in pick}):
        xs = [x for t, x in pick if t == tok]
        print(f"   RL {tok}: {summary(xs)}")
        if pick[0][0] == tok and len(xs) > 1:
            print(f"      without the first draw ({xs[0]:.2f}, the one that got this average its repeats): "
                  f"{summary(xs[1:])}")

    runs = [run for run in sorted(plain) if run in recipe]
    if runs:
        diff = {way: [score[way](recipe[run]) - score[way](plain[run]) for run in runs] for way in SCORES}
        print(f"3. W1311 minus plain RL ({label}), paired by fine-tuning run:")
        for way in (lead, other):
            print(f"   {'scored by' if way == lead else 'for comparison, scored by'} {SCORES[way]}: "
                  f"{paired(diff[way])}")
        print(f"   {'run':16} {'first':>6} {'mean':>6}")
        for i, run in enumerate(runs):
            print(f"   {run:16} {diff['first'][i]:+6.2f} {diff['mean'][i]:+6.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("tokens", nargs="?", default="4e7", help="RL math tokens, comma-separated (default 4e7)")
    parser.add_argument("--draws", choices=sorted(SCORES), default="first",
                        help="which score of a fine-tuning run leads (default first); both are printed")
    args = parser.parse_args()
    main(args.tokens.split(","), args.draws)
