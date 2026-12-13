#!/bin/bash
# RL from the best version of some fine-tuning studies, in one job (after those studies have finished):
#
#   bash experiments/rl_best.sh STUDIES [REPEATS] [MATH_TOKENS] [SAVE_EVERY]      e.g.  rl_best.sh stop1,abl1 3 2e7 100
#
# The best version is the one with the highest mean score over its repeats (at least 2) in those studies. RL starts from
# its first REPEATS repeats, r1 first (not from its best repeat, so the measured gain is not flattered by luck). Each run is
# called $TAG-VERSION-rN-TOKENS and analysed like in experiments/rl_run.sh. The log shows the ranking ("== version ...").
: "${TAG:?set TAG to the name of this job, which names its runs}"
studies=${1:?studies, e.g. stop1,abl1} repeats=${2:-3} tokens=${3:-2e7} every=${4:-100}
tags=$(python "experiments/rank_versions.py" "$studies" "$repeats") || { echo "== no version with at least 2 finished runs in $studies"; exit 1; }
specs=()
for t in $tags; do specs+=("$t:$tokens:$every"); done
bash "experiments/rl_series.sh" "${specs[@]}"
