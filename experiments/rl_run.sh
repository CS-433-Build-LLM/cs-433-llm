#!/bin/bash
# Reinforcement learning (the course's fixed pipeline) from an SFT checkpoint, in one job: the official evaluation of
# the start model, RL, the official evaluation of every saved RL checkpoint (the trend over RL), then an error
# analysis of the start and of the end.
#
#   bash experiments/rl_run.sh SFT_TAG MATH_TOKENS CODE_TOKENS [more chat_rl options...]
#   e.g. bash experiments/rl_run.sh d12-mathcode 1e7 1e7 --save-every 50
#
# The RL checkpoints are saved under the run's name TAG (rl:$TAG). Scores go to results/, the per-problem analyses to
# analysis/. RL starts with a fresh optimizer, so any GPU count that divides 16 works. W&B logs only if WANDB_RUN is set.
: "${TAG:?set TAG to the name of the RL run}"
NPROC=${NPROC:-1} WANDB_RUN=${WANDB_RUN:-dummy}
mkdir -p results analysis
base=${1:?SFT model tag} math=${2:?math tokens} code=${3:?code tokens}
shift 3
launch=(torchrun --standalone --nproc_per_node="$NPROC")
analyze() {  # analyze MODEL NAME
  "${launch[@]}" "experiments/analysis/error_analysis.py" --model "$1" --out "analysis/$2.jsonl" --summary "results/errors-$2.txt"
}

echo "== start model: sft:$base"
"${launch[@]}" -m scripts.evaluate -- --model "sft:$base" --output "results/start-$base.json" || exit 1
echo "== RL from sft:$base: $math math tokens, $code code tokens"
"${launch[@]}" -m scripts.chat_rl -- --model-tag "$base" --output-tag "$TAG" --math-tokens "$math" --code-tokens "$code" \
  --run "$WANDB_RUN" "$@" || { echo "== RL failed"; exit 1; }
echo "== evaluation of every saved RL checkpoint"
for f in "${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}/chatrl_checkpoints/$TAG"/model_*.pt; do
  step=$(basename "$f" .pt)
  step=${step#model_}
  "${launch[@]}" -m scripts.evaluate -- --model "rl:$TAG:$((10#$step))" --output "results/$TAG-step$step.json" \
    || echo "== evaluation of step $((10#$step)) failed"
done
echo "== error analysis of the start and of the end"
analyze "sft:$base" "start-$base" && analyze "rl:$TAG" "$TAG"
