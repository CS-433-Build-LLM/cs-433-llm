#!/bin/bash
# Re-evaluate fine-tuned checkpoints with their per-problem outputs saved, then measure how much of the score
# difference between repeats of a recipe is real (experiments/analysis/split_half.py), in one job:
#
#   bash experiments/evalsave.sh GROUPS_FILE
#
# GROUPS_FILE has one "group tag tag ..." line per recipe (blank lines and # comments allowed), each tag an SFT
# checkpoint. Each model's per-problem outputs go to analysis/out-TAG.jsonl. A model that is missing or fails is
# reported and skipped. The analysis goes to results/split-half-NAME.txt (NAME: the groups file's name).
# Run it on 4 GPUs, like the original evaluations: bf16 results depend on the batch shape, so on another GPU count
# a few near-ties could flip.
NPROC=${NPROC:-1}
groups=${1:?groups file}
[ -f "$groups" ] || { echo "== no groups file $groups"; exit 2; }
mkdir -p analysis results
failed=0 done_models=0
while read -r group rest; do
  [[ -z ${group:-} || $group == \#* ]] && continue
  read -r -a tags <<< "${rest%%#*}"   # the checkpoints, without a trailing comment
  for tag in "${tags[@]}"; do
    out=analysis/out-$tag.jsonl
    echo "== evaluate $tag ($group)"
    if torchrun --standalone --nproc_per_node="$NPROC" -m scripts.evaluate -- --model "sft:$tag" \
         --save-outputs "$out" < /dev/null; then
      done_models=$((done_models + 1))
    else
      echo "== evaluation of $tag failed"
      rm -f "$out"
      failed=$((failed + 1))
    fi
  done
done < "$groups"
echo "== evaluations done: $done_models completed, $failed failed"
python "experiments/analysis/split_half.py" "$groups" analysis > "results/split-half-$(basename "$groups" .txt).txt"
status=$?
[ "$status" -eq 0 ] || echo "== split-half analysis failed"
[ "$status" -eq 0 ] && [ "$failed" -eq 0 ]
