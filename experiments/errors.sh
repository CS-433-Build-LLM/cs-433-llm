#!/bin/bash
# Error analysis of each model given (experiments/analysis/error_analysis.py), in one job:
#
#   bash experiments/errors.sh sft:study7-g4-r1 sft:study4-allshort-r1 rl:rl-pilot-1 ...
#
# Each summary goes to results/errors-NAME.txt and the per-problem completions to
# analysis/NAME.jsonl. A failing analysis is reported and the others still run.
NPROC=${NPROC:-1}
failed=0
for model in "$@"; do
  name=${model#*:}
  name=${name//:/-}
  torchrun --standalone --nproc_per_node="$NPROC" "experiments/analysis/error_analysis.py" --model "$model" \
    --out "analysis/$name.jsonl" --summary "results/errors-$name.txt" \
    || { echo "== error analysis of $model failed"; failed=$((failed + 1)); }
done
[ "$failed" -eq 0 ]
