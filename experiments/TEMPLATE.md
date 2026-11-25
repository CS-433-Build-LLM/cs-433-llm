# YYYY-MM-DD short name

Copy this file to `experiments/<YYYY-MM-DD>-<short-name>/notes.md` and fill it in. Five lines now save an
evening in December: every number in the report must be reproducible from one commit.

**Question.** What do we want to learn? One sentence, ideally a hypothesis.

**Change.** The one thing that differs from the reference run, and which run that is.

**Setup.**
- Code: commit `<git rev-parse --short HEAD>` on branch `<branch>`, with a clean working tree
- Commands: the exact commands, or the runner and its environment variables
- Configs: data config, mixture, plan (paths in the repository)
- Platform: Gnoto, Colab, SCITAS or other; GPU model, NPROC, wall-clock time
- Compute, from the ledger: C_pretrain, C_SFT, C_RL in FLOPs and % of B; part of a submission candidate or exploratory
- Data: the manifest fingerprints, if the data was rebuilt

**Result.** Validation scores per subset: save the `python -m scripts.evaluate ... --output` JSON in this folder
as `eval.json`. Add the loss if it matters. A subset moves by up to 3.5 points by chance, a family by about 1.5.

**Checkpoint.** Where it is stored (never in git), with its tag and step.

**Conclusion.** What we decided, and the next step.

Owner:
