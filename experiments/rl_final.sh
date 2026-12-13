#!/bin/bash
# The final candidates: RL from the K best fine-tuned runs of some jobs (experiments/rl_top.sh), with code RL only if a test
# job showed that it helps (experiments/code_or_math.py: the same SFT models RL'd with and without code tokens, paired).
#
#   bash experiments/rl_final.sh K MATH_TOKENS STUDIES TEST_JOB BASE_JOBS [CODE_TOKENS]
#   e.g. bash experiments/rl_final.sh 2 4e7 cand13 crl1 cand10,code7 1e7
#
# The log shows the pairs ("== pair ..."), the choice ("== rl_final: N code tokens") and the ranking ("== top ...").
: "${TAG:?set TAG to the name of this job, which names its runs}"
k=${1:?how many runs} tokens=${2:?math tokens} studies=${3:?jobs to choose from} test=${4:?test job} bases=${5:?jobs without code}
dose=${6:-1e7}
code=$(python "experiments/code_or_math.py" "$test" "$bases" "$dose") || code=0
echo "== rl_final: $code code tokens"
bash "experiments/rl_top.sh" "$k" "$tokens" 100 "$studies" "$code"
