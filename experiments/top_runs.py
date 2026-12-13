"""The best fine-tuned runs of some jobs, by official score, as the checkpoint names to start RL from.

  python experiments/top_runs.py K [STUDIES]      prints e.g.  cand10-gp4-r4 cand10-gp4-r1

STUDIES: jobs to choose from, comma-separated (default: this job, $TAG). A run is a results/STUDY-VARIANT-rN.json of
one of them (fine-tuning runs and soups; RL checkpoints are left out). The ranking goes to stderr, one "== top" line
each. Exit 1 if there is no finished run. TOP_VARIANT=v (environment) ranks only the STUDY-v-rN runs, for example
the plain fine-tuning runs of a job that also holds their soups.
"""
import glob
import json
import os
import re
import sys

RESULTS = os.environ.get("RESULTS_DIR", "results")  # the evaluation results of every run (run from the repository root)
k = int(sys.argv[1])
studies = (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else os.environ.get("TAG", "")).split(",")
variant = os.environ.get("TOP_VARIANT", "")
runs = []
for study in filter(None, studies):
    for path in glob.glob(os.path.join(RESULTS, f"{study}-*-r*.json")):
        name = os.path.basename(path)[:-len(".json")]
        if not re.fullmatch(rf"{re.escape(study)}-[A-Za-z0-9_.]+-r\d+", name):
            continue
        if variant and not re.fullmatch(rf"{re.escape(study)}-{re.escape(variant)}-r\d+", name):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                runs.append((100 * json.load(f)["summary"]["final_score"], name))
        except (OSError, ValueError, KeyError, TypeError):
            continue
if not runs:
    sys.exit(1)
runs.sort(reverse=True)
for i, (score, name) in enumerate(runs):
    print(f"== top {i + 1}: {name} {score:.2f}" + ("  <- RL" if i < k else ""), file=sys.stderr)
print(" ".join(name for _, name in runs[:k]))
