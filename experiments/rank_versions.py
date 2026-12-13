"""The best version of some fine-tuning studies, by mean score over its repeats, as the checkpoint names to start RL from.

  python experiments/rank_versions.py stop1,abl1 [REPEATS]      prints e.g.  stop1-stop3-r1 stop1-stop3-r2 stop1-stop3-r3

The ranking goes to stderr, one "== version" line each. Versions with fewer than 2 finished runs are left out. Exit 1 if
there is none.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

RESULTS = os.environ.get("RESULTS_DIR", "results")  # the evaluation results of every run (run from the repository root)
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
runs = defaultdict(dict)  # (study, version) -> {repeat: score}
for study in sys.argv[1].split(","):
    for path in glob.glob(os.path.join(RESULTS, f"{study}-*-r*.json")):
        m = re.fullmatch(rf"{re.escape(study)}-(.+)-r(\d+)\.json", os.path.basename(path))
        try:
            with open(path, encoding="utf-8") as f:
                runs[study, m.group(1)][int(m.group(2))] = 100 * json.load(f)["summary"]["final_score"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
ranked = sorted(((sum(r.values()) / len(r), key, r) for key, r in runs.items() if len(r) >= 2), key=lambda x: x[0], reverse=True)
for mean, (study, name), r in ranked:
    print(f"== version {study}-{name}: mean {mean:.2f} over {len(r)} runs ({', '.join(f'{r[k]:.2f}' for k in sorted(r))})", file=sys.stderr)
if not ranked:
    sys.exit(1)
_, (study, name), r = ranked[0]
print(" ".join(f"{study}-{name}-r{k}" for k in sorted(r)[:repeats]))
