"""The best checkpoint of a finished fine-tuning study, chosen on the validation suite (allowed: selection).

    python experiments/best_checkpoint.py RUN      e.g. study3 -> study3-b256-r2

The variant with the best mean official score over its repeats, then its best repeat. Prints the checkpoint tag, or
nothing (exit 1) if the run has no results yet.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

RESULTS = os.environ.get("RESULTS_DIR", "results")  # the evaluation results of every run (run from the repository root)
groups = defaultdict(list)
for path in glob.glob(os.path.join(RESULTS, f"{sys.argv[1]}-*.json")):
    try:
        with open(path, encoding="utf-8") as f:
            score = json.load(f)["summary"]["final_score"]
    except (OSError, ValueError, KeyError, TypeError):
        continue
    tag = os.path.basename(path)[: -len(".json")]
    groups[re.sub(r"-r\d+$", "", tag)].append((score, tag))
if not groups:
    sys.exit(1)
best = max(groups.values(), key=lambda runs: sum(s for s, _ in runs) / len(runs))
print(max(best)[1])
