"""The best versions of finished fine-tuning studies, as a new variants file for experiments/sft_batch.sh.

  python experiments/pick_best.py TOP STUDY:VARIANTS_FILE [STUDY:VARIANTS_FILE ...] > followup.txt

Ranks the versions of every study by their mean official score over the repeats (at least 2), and writes the lines of the
TOP best ones. Picking the best of many versions makes it look better than it is, so the next job runs them again: judge
them by those fresh repeats only. The ranking goes to the log (stderr), the variants to stdout. Exit 1: nothing to pick.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

RESULTS = os.environ.get("RESULTS_DIR", "results")  # the evaluation results of every run (run from the repository root)
top, studies = int(sys.argv[1]), [a.split(":", 1) for a in sys.argv[2:]]
candidates = []
for study, variants_file in studies:
    lines = {}
    for line in open(variants_file, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            lines[line.split()[0]] = line.rstrip("\n")
    scores = defaultdict(list)
    for path in glob.glob(os.path.join(RESULTS, f"{study}-*-r*.json")):
        m = re.fullmatch(rf"{re.escape(study)}-(.+)-r(\d+)\.json", os.path.basename(path))
        try:
            with open(path, encoding="utf-8") as f:
                scores[m.group(1)].append(100 * json.load(f)["summary"]["final_score"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    for name, values in scores.items():
        if name in lines and len(values) >= 2:
            candidates.append((sum(values) / len(values), name, study, values, lines[name]))
candidates.sort(key=lambda c: -c[0])
for i, (mean, name, study, values, _) in enumerate(candidates):
    print(f"== candidate {i + 1}: {study} {name} {mean:.2f} ({', '.join(f'{v:.2f}' for v in sorted(values, reverse=True))})"
          + (" -> runs again" if i < top else ""), file=sys.stderr)
if not candidates:
    print("== no finished version to pick from", file=sys.stderr)
    sys.exit(1)
print("# picked by experiments/pick_best.py from " + ", ".join(s for s, _ in studies))
for _, name, study, _, line in candidates[:top]:
    print(line)
