#!/usr/bin/env bash
# Keeps large files and credentials out of git.
#
#   bash tools/check_hygiene.sh --staged        # what the next commit contains (pre-commit hook)
#   bash tools/check_hygiene.sh --commit [REV]  # a whole commit, default HEAD (CI)
#
# Fails on a file over 5 MB (data and checkpoints belong in $NANOCHAT_BASE_DIR, never in git) and on text
# that looks like an access token or a private key. Matches are reported by file name only, never printed.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
max_mb=5
max_bytes=$((max_mb * 1024 * 1024))
# access tokens (GitHub, Hugging Face, sk- style API keys, AWS, Slack, W&B) and private key blocks
secret_re='gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{30,}|(^|[^A-Za-z0-9_-])sk-[A-Za-z0-9_-]{32,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}|WANDB_API_KEY[[:space:]]*[=:][[:space:]]*["'"'"']?[0-9a-f]{40}|-----BEGIN ([A-Z]+ )?PRIVATE KEY-----'
self=tools/check_hygiene.sh

case "${1:-}" in
  --staged) mode=staged; where="the staged changes" ;;
  --commit) mode=commit; rev="${2:-HEAD}"; where="commit $rev"
            git rev-parse -q --verify "$rev^{commit}" >/dev/null || { echo "check_hygiene: unknown revision '$rev'" >&2; exit 2; } ;;
  *) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

fail=0

# 1. large files: "<size> <path>" for every file in the index or the commit
if [ "$mode" = staged ]; then
  sizes=$(git ls-files -s | awk -F'\t' '{split($1, a, " "); print a[2], $2}' \
          | git cat-file --batch-check='%(objectsize) %(rest)')
else
  sizes=$(git ls-tree -r -l "$rev" | awk -F'\t' '{split($1, a, " "); print a[4], $2}')
fi
large=$(printf '%s\n' "$sizes" | awk -v max="$max_bytes" '$1 ~ /^[0-9]+$/ && $1 > max {printf "    %s (%.1f MB)\n", substr($0, index($0, " ") + 1), $1 / 1048576}')
if [ -n "$large" ]; then
  echo "check_hygiene: files over $max_mb MB. Keep data and checkpoints in \$NANOCHAT_BASE_DIR:"
  printf '%s\n' "$large"
  fail=1
fi

# 2. secrets, reported by file name only
if [ "$mode" = staged ]; then
  hits=$(git grep --cached -l -I -E -e "$secret_re" -- . ":(exclude)$self" || true)
else
  hits=$(git grep -l -I -E -e "$secret_re" "$rev" -- . ":(exclude)$self" | sed "s|^$rev:||" || true)
fi
if [ -n "$hits" ]; then
  echo "check_hygiene: these files contain what looks like a token or a private key:"
  printf '%s\n' "$hits" | sed 's/^/    /'
  echo "  Remove it, and revoke the token if it was ever pushed."
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "check_hygiene: FAILED for $where"
  exit 1
fi
echo "check_hygiene: OK, no large files or secrets in $where"
