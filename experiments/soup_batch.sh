#!/bin/bash
# Model soups in one job: each line of SOUPS_FILE averages the weights of some fine-tuned checkpoints
# (experiments/soup.py) and evaluates the result.
#
#   bash experiments/soup_batch.sh SOUPS_FILE [sft|rl]
#
# SOUPS_FILE has one "name reference ingredient ingredient ..." line per soup (blank lines and # comments allowed).
# An ingredient is TAG (its last step), TAG:STEP or TAG:STEP+ (every saved step from STEP on); the reference is the
# checkpoint the spread of the ingredients is measured from ([SOURCE:]TAG, e.g. the base tag, or sft:TAG for RL soups;
# - for none). The second argument says where the ingredients live: sft (default) or rl. Each soup is called
# $TAG-name: its checkpoint and results/$TAG-name.json carry that name, so soups named like x2-r1, x2-r2 are reported as
# repeats of x2. A failing soup is reported and the others still run.
: "${TAG:?set TAG to the name of this job, which names its runs}"
NPROC=${NPROC:-1}
soups=${1:?soups file} source=${2:-sft}
[ -f "$soups" ] || { echo "== no soups file $soups"; exit 2; }
[[ $source == sft || $source == rl ]] || { echo "== soups: source must be sft or rl, not $source"; exit 2; }
failed=0 done_soups=0
while read -r name base rest; do
  [[ -z ${name:-} || $name == \#* ]] && continue
  read -r -a tags <<< "${rest%%#*}"   # the ingredients, without a trailing comment
  out=$TAG-$name
  reference=(--base "$base")
  [ "$base" = "-" ] && reference=()
  echo "== soup $out: ${tags[*]} (reference $base)"
  if python -m scripts.soup "$out" "${tags[@]}" --source "$source" "${reference[@]}" < /dev/null \
     && torchrun --standalone --nproc_per_node="$NPROC" -m scripts.evaluate -- --model "$source:$out" \
          --output "results/$out.json" < /dev/null; then
    done_soups=$((done_soups + 1))
  else
    echo "== soup $out failed"
    failed=$((failed + 1))
  fi
done < "$soups"
echo "== soups done: $done_soups completed, $failed failed"
[ "$failed" -eq 0 ]
