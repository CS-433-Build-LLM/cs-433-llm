# Team guide

How we work in this repository. Read it once before your first commit (5 minutes). `README.md` is the course
handout, unchanged. The binding rules are in `project_description_BuildYourOwnLLM.pdf`.

## 1. Get started

On a laptop or a GPU machine:

```bash
git clone <URL from the green "Code" button on GitHub> cs433-llm
cd cs433-llm
git config core.hooksPath .githooks    # once per clone: turns on the pre-commit checks
uv sync --extra cpu                     # laptop; on a GPU machine: uv sync --extra gpu
source .venv/bin/activate
bash runs/smoke_cpu.sh                  # about 10 minutes: every stage on tiny data
```

Data, tokenizers and checkpoints go to `$NANOCHAT_BASE_DIR` (default `~/.cache/nanochat`), never into the
repository. On a GPU machine, point it at the biggest disk: `export NANOCHAT_BASE_DIR=<big disk>/nanochat`.
Notes for Gnoto and Colab are in section 6.

## 2. Rules that can cost us the grade

Breaking one of these means 0 on performance and minus 30% on the final grade (handout section 7). When in
doubt, ask on Ed first.

1. **Never edit the fixed files.** They are listed in `tools/fixed_files.txt`: the evaluation, the solver, the
   data pipeline and catalog, the tokenizer, the optimizers, the RL stage and `data/val/`. The graders put back
   their own copy. The pre-commit hook and CI refuse any change. To undo one:
   `git checkout origin/upstream -- <file>`.
2. **Training data comes only from the catalog**, built by `scripts/prepare_data.py`. Filters may only select.
3. **No synthetic data of our own.** That means no generated or templated problems, no text written, rewritten
   or translated by any model, and no outputs of our own models saved as data. RL through `scripts/chat_rl.py`
   is allowed.
4. **`data/val/` is never training data.** Use it for evaluation, checkpoint selection and tuning only.
5. **Every training stage records its compute in the checkpoint ledger.** The provided scripts already do this.
   New training code must call `ledger_add_stage`.
6. **No closed models in the data path.** API models such as GPT, Claude or Gemini may not score, select or
   produce training data.

## 3. Branches, commits and pull requests

- `main` always works: the smoke test passes on it.
- Work on a short-lived branch named after its topic: `pre/<topic>` for pretraining, `post/<topic>` for
  fine-tuning, `infra/<topic>` for tooling.
- Open a pull request into `main` when the change is ready, and merge it once CI is green. Ask a teammate to
  review when you change shared code (`nanochat/`, `scripts/`, `runs/experiment.sh`). The author can merge their
  own configs, filters and experiment notes.
- Commit small and often, with a message that says what changed and why.
- Never force-push to `main` or rewrite its history.
- Never commit checkpoints or data. CI rejects files over 5 MB and anything that looks like an access token.

A normal session:

```bash
git switch main && git pull              # get everyone's merged work
git switch -c pre/fineweb-edu-filter     # or: git switch <your existing branch> && git merge main
# ... edit, then: git add -p && git commit -m "What and why"
git push -u origin pre/fineweb-edu-filter     # then open the pull request on GitHub
```

The checks need only git and bash, so they work on Windows (Git Bash) too. In an emergency,
`git commit --no-verify` skips the hook, but CI still checks every push.

## 4. Where things go

| What | Where |
|---|---|
| Data configs, pretraining mixtures, budget plans | `configs/data/`, `configs/mixtures/`, `configs/plans/` |
| Data filters | `filters/<topic>.py`, used as `"filter": "filters.<topic>:<function>"` |
| Launch scripts | `runs/`. `runs/experiment.sh` becomes the runner that rebuilds our final model |
| Experiment notes and their small results | `experiments/<YYYY-MM-DD>-<name>/` (copy `experiments/TEMPLATE.md`) |
| Raw evaluation outputs | `results/` (ignored by git) |
| Data, tokenizer, checkpoints | `$NANOCHAT_BASE_DIR`, outside the repository |

## 5. Record every experiment that informs a decision

Each such run gets a folder `experiments/<YYYY-MM-DD>-<short-name>/` with `notes.md` (from the template) and the
JSON written by `python -m scripts.evaluate ... --output`. The note gives the commit, the exact command, the
compute from the ledger and where the checkpoint lives. Every number in the report must be reproducible from one
commit, and the methodology grade (30 points) rewards clear hypotheses and controlled ablations.

## 6. Gnoto and Colab

- The repository is private, so a notebook platform needs your GitHub credentials to clone it. How you set
  that up is up to you. Because the repository belongs to an organization, a GitHub fine-grained token can be
  limited to this one repository.
- Sessions drop. Save checkpoints often (`--save-every`) and resume pretraining with `--resume-from-step`.
  Keep checkpoints on storage that survives the session: your Gnoto home, or Google Drive on Colab.

## 7. Starter-kit updates

The `upstream` branch holds the starter kit exactly as released. The tag `starter` marks the version we started
from (upstream commit `a5c7c4a`). If the TAs publish a new version, say so in the team chat. One of us then:

1. adds it as a new commit on `upstream`;
2. merges `upstream` into `main`;
3. refreshes the manifest with `bash tools/check_fixed_files.sh --update upstream`.

## 8. Before the deadline (Dec 17)

- `README.md` becomes our own documentation (rubric E). The handout README moves to `docs/`.
- `runs/experiment.sh` rebuilds the submitted model from scratch on a fresh `$NANOCHAT_BASE_DIR`.
- The graded commit is a tag, and `bash tools/check_fixed_files.sh --commit <tag>` must pass on it.
