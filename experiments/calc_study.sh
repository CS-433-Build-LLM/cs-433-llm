#!/bin/bash
# A fine-tuning study (experiments/sft_batch.sh) with its calculator analysis, in one job:
#
#   bash experiments/calc_study.sh BASE_TAG VARIANTS_FILE [REPEATS] [DATA_CONFIG]
#
# 1. DATA_CONFIG, if given: builds its extra sources first (configs/data/; a built source is not rebuilt).
# 2. Every variant, REPEATS times, each evaluated (results/$TAG-variant-rN.json).
# 3. An error analysis of every run that finished (results/errors-*.txt, analysis/*.jsonl).
# 4. results/digest-$TAG.txt: calculator use by problem type and how the answers start (experiments/analysis/calc_digest.py).
# A step that fails is reported and the next ones still run. Run it from the repository root with TAG (the study's
# name) and NPROC set, as for experiments/sft_batch.sh.
: "${TAG:?set TAG to the study name}"
base=${1:?base model tag} variants=${2:?variants file} repeats=${3:-1} sources=${4:-}
status=0
if [ -n "$sources" ]; then
  python -m scripts.prepare_data --config "$sources" \
    || { echo "== building the sources of $sources failed: the variants that use them will fail too"; status=1; }
fi
bash "experiments/sft_batch.sh" "$base" "$variants" "$repeats" || status=1
models=()
for f in results/"$TAG"-*.json; do
  [ -e "$f" ] && models+=("sft:$(basename "$f" .json)")
done
if [ ${#models[@]} -gt 0 ]; then
  bash "experiments/errors.sh" "${models[@]}" || status=1
  python "experiments/analysis/calc_digest.py" analysis/"$TAG"-*.jsonl > "results/digest-$TAG.txt" || status=1
fi
exit $status
