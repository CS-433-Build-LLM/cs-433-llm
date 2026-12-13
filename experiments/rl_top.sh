#!/bin/bash
# RL from the K best fine-tuned runs (by official score), in one job, for the final pick:
#
#   bash experiments/rl_top.sh K MATH_TOKENS [SAVE_EVERY] [STUDIES] [CODE_TOKENS]      e.g.  rl_top.sh 2 4e7 100
#                                                                                     or    rl_top.sh 2 4e7 100 cand10 1e7
#
# STUDIES: jobs to choose from, comma-separated (default or empty: this job). CODE_TOKENS: RL tokens on code problems
# (default 0, math only). Within one recipe, a run's SFT score predicts its score after RL (correlation 0.6 over 57
# runs), so training more SFT runs and RL from the best ones only gives better candidates for the same GPU time. Each RL
# run is named as in experiments/rl_series.sh ($TAG-SFT_TAG-MATH_TOKENS). The log shows the ranking ("== top ...").
: "${TAG:?set TAG to the name of this job, which names its runs}"
k=${1:?how many runs} tokens=${2:?math tokens, e.g. 4e7} every=${3:-100} studies=${4:-$TAG} code=${5:-0}
tags=$(python "experiments/top_runs.py" "$k" "$studies") || { echo "== rl_top: no finished run in $studies"; exit 1; }
specs=()
for t in $tags; do specs+=("$t:$tokens:$every:$code"); done
bash "experiments/rl_series.sh" "${specs[@]}"
