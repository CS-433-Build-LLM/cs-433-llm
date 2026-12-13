#!/bin/bash
# Several RL runs in one job (experiments/rl_run.sh for each), then one calculator digest of all of them (and of the
# study's own runs, $TAG-*, when the same job trained them), in results/digest-$TAG.txt:
#
#   bash experiments/rl_series.sh SFT_TAG:MATH_TOKENS[:SAVE_EVERY[:CODE_TOKENS]] ...
#   e.g. bash experiments/rl_series.sh calc5-plain-r1:2e7:50 calc5-plain-r1:4e7:100
#
# Each run is called $TAG-SFT_TAG-MATH_TOKENS, for example rl2-calc5-plain-r1-2e7 (its checkpoints, W&B run and results).
# A failing run is reported and the others still run. TAG = this series' name; W&B logs only if WANDB_RUN is set.
: "${TAG:?set TAG to the series name}"
failed=0
for spec in "$@"; do
  IFS=: read -r base tokens every code <<< "$spec"
  every=${every:-50} code=${code:-0}
  name=$TAG-$base-$tokens
  echo "== RL series: $base, $tokens math tokens, $code code tokens, checkpoint every $every steps -> $name"
  run=dummy; [ -n "${WANDB_RUN:-}" ] && [ "$WANDB_RUN" != dummy ] && run=$name
  TAG=$name WANDB_RUN=$run bash "experiments/rl_run.sh" "$base" "$tokens" "$code" --save-every "$every" \
    || { echo "== RL series: $name failed"; failed=$((failed + 1)); }
done
starts=()
for spec in "$@"; do  # the start models, each once
  f=analysis/start-${spec%%:*}.jsonl
  [ -e "$f" ] && [[ " ${starts[*]} " != *" $f "* ]] && starts+=("$f")
done
mapfile -t files < <(printf '%s\n' analysis/"$TAG"-*.jsonl "${starts[@]}" | LC_ALL=C sort)
python "experiments/analysis/calc_digest.py" "${files[@]}" > "results/digest-$TAG.txt" || failed=$((failed + 1))
echo "== RL series done: $# run(s), $failed problem(s)"
[ "$failed" -eq 0 ]
