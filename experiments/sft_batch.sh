#!/bin/bash
# A fine-tuning study in one job: several SFT mixtures from one base model, each run REPEATS times, each evaluated.
#
#   bash experiments/sft_batch.sh BASE_TAG VARIANTS_FILE [REPEATS] [more chat_sft options...]
#
# VARIANTS_FILE has one "name mixture [chat_sft options]" line per variant (blank lines and # comments allowed), e.g.
#   nosmol  gsm8k:4,mbpp:8,tinygsm:1
#   b128    gsm8k:4,mbpp:8,tinygsm:1   --batch-size=128
# A variant's own options come after the study's (more chat_sft options...), so they win.
# Each run is called $TAG-name-rN (TAG = the study's name, e.g. TAG=code8): its checkpoint and results/$TAG-name-rN.json
# carry that name, and so does its W&B run if WANDB_RUN is set (W&B is off otherwise). Only the final checkpoint is
# saved, unless the options say otherwise. A failing run is reported and the others still run.
# Run it from the repository root, on as many GPUs (NPROC) as the base model was pretrained on: SFT starts from its
# optimizer state, saved per GPU. The studies ran on 4 GPUs.
: "${TAG:?set TAG to the study name}"
NPROC=${NPROC:-1}
base=${1:?base model tag} variants=${2:?variants file} repeats=${3:-1}
shift $(($# < 3 ? $# : 3))
[ -f "$variants" ] || { echo "== no variants file $variants"; exit 2; }
launch=(torchrun --standalone --nproc_per_node="$NPROC" -m)
wandb_name() { if [ -n "${WANDB_RUN:-}" ] && [ "$WANDB_RUN" != dummy ]; then echo "$1"; else echo dummy; fi; }
failed=0 done_runs=0
while read -r name mixture rest; do
  [[ -z ${name:-} || $name == \#* ]] && continue
  read -r -a opts <<< "${rest%%#*}"   # the variant's own chat_sft options, without a trailing comment
  for r in $(seq 1 "$repeats"); do
    tag=$TAG-$name-r$r
    echo "== run $tag: $mixture${opts[*]:+ ${opts[*]}}"
    if "${launch[@]}" scripts.chat_sft -- --run="$(wandb_name "$tag")" --model-tag="$base" --output-tag="$tag" --mixture="$mixture" \
         --device-batch-size=32 --val-every=0 --save-every=-1 "$@" "${opts[@]}" \
       && "${launch[@]}" scripts.evaluate -- --model "sft:$tag" --output "results/$tag.json"; then
      done_runs=$((done_runs + 1))
    else
      echo "== run $tag failed"
      failed=$((failed + 1))
    fi
  done
done < "$variants"
echo "== study done: $done_runs run(s) completed, $failed failed"
[ "$failed" -eq 0 ]
