#!/bin/bash
# RL from the soups of the K best fine-tuned runs of a job, ranked by the fine-tuned runs' own official score (the best
# pre-screen: r 0.47 with soup RL over 17 W1311 soups; the soup's own SFT score only r 0.23):
#
#   bash experiments/rl_soup_top.sh K MATH_TOKENS [SAVE_EVERY] [STUDY] [VARIANT] [SOUP]
#   e.g. bash experiments/rl_soup_top.sh 3 6e7 100 cand15 gp4 w1311
#
# Ranks the runs STUDY-VARIANT-rN (default variant gp4) and RLs STUDY-SOUP-rN (default soup w1311) of the K best, named
# as in experiments/rl_series.sh ($TAG-STUDY-SOUP-rN-MATH_TOKENS). The log shows the ranking ("== top ...").
# TOP_SKIP=n (environment) skips the n best first and RLs the next K (ranks n+1 to n+K), e.g. after another job took them.
: "${TAG:?set TAG to the name of this job, which names its runs}"
k=${1:?how many runs} tokens=${2:?math tokens, e.g. 6e7} every=${3:-100} study=${4:-$TAG} variant=${5:-gp4} soup=${6:-w1311}
skip=${TOP_SKIP:-0}
tags=$(TOP_VARIANT=$variant python "experiments/top_runs.py" "$((k + skip))" "$study") \
  || { echo "== rl_soup_top: no finished $variant run in $study"; exit 1; }
read -r -a ranked <<< "$tags"
picked=("${ranked[@]:$skip:$k}")
[ ${#picked[@]} -gt 0 ] || { echo "== rl_soup_top: fewer than $((skip + 1)) finished $variant runs in $study"; exit 1; }
specs=()
for t in "${picked[@]}"; do specs+=("${t/-$variant-/-$soup-}:$tokens:$every"); done
echo "== rl_soup_top: RL from ${specs[*]}"
bash "experiments/rl_series.sh" "${specs[@]}"
