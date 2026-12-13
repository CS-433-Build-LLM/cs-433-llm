"""The candidate for the next version of the recipe, chosen from the results of earlier studies, as a variants file.

  python experiments/final_candidate.py > candidate.txt

It starts from the best calculator version and adds the TinyGSM sources of the best code1 version, if those helped:
  best       the calculator version with the best mean score over its fresh repeats in calc5 (chosen among the 2 that calc5
             ran again); without calc5's results, the best of calc2 and calc4 by mean score (2 runs or more)
  bestcode   the same, with the extra sources of code1's best version. Only written if that version reached python_math
             78.1 (the d14 reference of 77.1, plus 1) without losing more than half a point on the total score (34.9)
Run both: best is the control for bestcode, from the same job. The log shows why each was chosen (lines that start with
"== "). Exit 1: no calculator result to start from.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

RESULTS = os.environ.get("RESULTS_DIR", "results")  # the evaluation results of every run (run from the repository root)
CONFIGS = "experiments/configs"
REFERENCE_SCORE, REFERENCE_PYMATH = 34.9, 77.1
BASE_MIXTURE = {"gsm8k:4", "mbpp:8", "tinygsm_all:2", "metamathqa:2"}


def log(text):
    print("== " + text, file=sys.stderr)


def read_variants(path):
    """{name: rest of the line} of a variants file, {} if it does not exist."""
    out = {}
    try:
        for line in open(path, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                name, rest = line.split(None, 1)
                out[name] = " ".join(rest.split())
    except OSError:
        pass
    return out


def scores(study):
    """{version: [(score, python_math), ...]} of a study's finished runs, in %."""
    out = defaultdict(list)
    for path in glob.glob(os.path.join(RESULTS, f"{study}-*-r*.json")):
        m = re.fullmatch(rf"{re.escape(study)}-(.+)-r\d+\.json", os.path.basename(path))
        try:
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)["summary"]
            out[m.group(1)].append((100 * summary["final_score"], 100 * summary["subsets"]["code/python_math"]["accuracy"]))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return out


def mean(values):
    return sum(values) / len(values)


def best_calculator_version():
    """(name, mixture and options, description) of the version to build on, or None."""
    calc5 = {n: r for n, r in scores("calc5").items() if len(r) >= 2}
    variants = read_variants(os.path.join(RESULTS, "calc5-followup.txt"))
    fresh = sorted(((mean([s for s, _ in r]), n) for n, r in calc5.items() if n in variants), reverse=True)
    for m, n in fresh:
        log(f"calc5 {n}: {m:.2f} over {len(calc5[n])} fresh runs")
    if fresh:
        m, n = fresh[0]
        return n, variants[n], f"calc5's {n}, {m:.2f} over {len(calc5[n])} fresh runs"
    candidates = []
    for study in ("calc2", "calc4"):
        lines = read_variants(os.path.join(CONFIGS, f"sft_{study.replace('calc', 'calc_')}.txt"))
        for n, r in scores(study).items():
            if n in lines and len(r) >= 2:
                candidates.append((mean([s for s, _ in r]), n, lines[n], study, len(r)))
    if not candidates:
        return None
    m, n, line, study, k = max(candidates)
    log(f"calc5 has no usable results: {study}'s {n} is the best of calc2 and calc4 ({m:.2f} over {k} runs)")
    return n, line, f"{study}'s {n}, {m:.2f} over {k} runs (selected, so probably a little high)"


def best_code_version():
    """(name, extra sources) of code1's best version if it helped python_math without hurting the score, else None."""
    lines = read_variants(os.path.join(CONFIGS, "sft_code_1.txt"))
    found = []
    for n, runs in scores("code1").items():
        if n not in lines or len(runs) < 2:
            continue
        score, pymath = mean([s for s, _ in runs]), mean([p for _, p in runs])
        ok = pymath >= REFERENCE_PYMATH + 1 and score >= REFERENCE_SCORE - 0.5
        log(f"code1 {n}: score {score:.2f}, python_math {pymath:.1f} over {len(runs)} runs (reference {REFERENCE_SCORE}, {REFERENCE_PYMATH})"
            + (" -> helped" if ok else ""))
        if ok:
            extra = [part for part in lines[n].split()[0].split(",") if part not in BASE_MIXTURE]
            if extra:
                found.append((pymath, n, extra))
    return None if not found else max(found)[1:]


def main():
    base = best_calculator_version()
    if base is None:
        log("no calculator version with results yet: nothing to build on")
        sys.exit(1)
    name, rest, why = base
    mixture, options = (rest.split(None, 1) + [""])[:2]
    log(f"best = {why}")
    print(f"# chosen by experiments/final_candidate.py: {why}")
    print(f"best  {mixture}  {options}".rstrip())
    code = best_code_version()
    if code is None:
        log("no code1 version helped enough: best runs alone")
        return
    version, extra = code
    present = {part.split(":")[0] for part in mixture.split(",")}
    extra = [e for e in extra if e.split(":")[0] not in present]
    log(f"bestcode = best plus code1's {version}: {','.join(extra)}")
    print(f"bestcode  {mixture},{','.join(extra)}  {options}".rstrip())


if __name__ == "__main__":
    main()
