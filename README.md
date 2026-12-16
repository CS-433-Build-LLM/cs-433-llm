# A small math-and-code language model under a 3e18 FLOP budget

CS-433 Project 2, option A: train a language model from scratch, within B = 3 × 10¹⁸ FLOPs for all training, that
solves grade-school math and basic Python problems as well as possible. This repository is our submission, built on
the course's fork of nanochat [1]. The course handout is in [docs/COURSE_README.md](docs/COURSE_README.md) (code
comments that cite "README §N" refer to it); the binding rules are in `project_description_BuildYourOwnLLM.pdf`.

## Result

The submitted model, evaluated on the validation suite (`data/val`) with the official evaluation on 4 GPUs (one greedy
answer per problem; [results/tok1-tok1-c3-r1-6e7-step001134.json](results/tok1-tok1-c3-r1-6e7-step001134.json)):

| Subset | Problems | Accuracy |
|---|---:|---:|
| math / arithmetic | 200 | 82.0 % |
| math / gsm8k_easy | 147 | 65.3 % |
| code / python_math | 200 | 78.0 % |
| code / mbpp_easy | 91 | 13.2 % |
| **Score** = ½ math (73.65) + ½ code (45.59) | 638 | **59.62** |

Evaluated exactly as the graders run it, from the package on one GPU (`python -m scripts.evaluate --submission
submission`), the same weights score 59.18
([results/fresh1-pick-package.json](results/fresh1-pick-package.json)): the GPU count and the batch shape change the
bf16 numerics, and with them a few answers.

| Compute (the checkpoint's ledger) | FLOPs | Share of B |
|---|---:|---:|
| Pretraining | 2.240 × 10¹⁸ | 74.7 % |
| Fine-tuning (SFT) | 5.972 × 10¹⁷ | 19.9 % |
| RL (6 × 10⁷ math tokens, no code tokens) | 1.002 × 10¹⁷ | 3.3 % |
| Data selection (rule-based filters only) | 0 | 0 % |
| **Total** | **2.938 × 10¹⁸** | **97.9 %** |

**How to read 59.62.** The submitted model is the best final model of all our runs on the validation suite, so its
score is optimistic. What the recipe gives without that selection, computed from [results/](results/) by
`python experiments/analysis/recipe_spread.py`:

- RL alone, repeated from the same fine-tuned and averaged model once it had been chosen: 57.75 ± 1.28 (mean ±
  standard deviation, 5 draws with 6 × 10⁷ math tokens, the submitted one included) and 57.44 ± 0.74 (9 draws with
  4 × 10⁷ tokens; its first draw, 59.40, is left out, since that high score is why it was repeated).
- The whole recipe from fine-tuning on: **53.61 ± 3.89** over 17 fine-tuning runs, each scored by its first RL draw
  with 4 × 10⁷ tokens (which score like 6 × 10⁷ on the same model, above). The first draw is what one run of the
  recipe gives. We drew again only from averages whose first draw was high, so scoring each run by the mean of its
  draws (53.33 ± 3.55) pulls only high scores down. All 17 start from the same pretrained model; a run from scratch
  also draws a new pretraining.
- One rebuild from scratch with `runs/experiment.sh` (its own data, pretraining, fine-tuning and RL): **51.67**, inside
  that spread ([below](#reproduce-the-model-from-scratch)).

## The checkpoint

GitHub release [v1.0](../../releases/tag/v1.0) of this repository, asset `submission.tar.gz` (980,699,019 bytes,
sha256 `cac5a3ceefc6092435f5a5c00c6e252b10c34c0f740b8249a667d1e956e2adb8`). It unpacks to `submission/`: the model
(`policy/model_001134.pt`, a depth-14 nanochat transformer after 1,134 RL steps, with its metadata and tokenizer), the
data manifest (every source with its fingerprint and decontamination counts), the data card, and the runner.
From the repository root:

```bash
tar -xzf submission.tar.gz && python -m scripts.evaluate --submission submission
```

On one L40S this evaluation took 42 s for the 638 validation problems
([results/fresh1-log.txt](results/fresh1-log.txt), the last line).

## Reproduce the model from scratch

```bash
NPROC=4 bash runs/experiment.sh
```

One command, from a fresh clone, with an empty `$NANOCHAT_BASE_DIR` (default `~/.cache/nanochat`). It needs one node
with GPUs (the model was trained on 4 NVIDIA L40S), and network access: `uv` installs the locked environment
(`uv.lock`; `requirements.txt` is the same pin list for pip) and the data pipeline downloads the catalog. Stages:

1. **Data** ([configs/data/final.json](configs/data/final.json)): FineWeb, FineMath and CodeParrot for pretraining;
   GSM8K, MBPP, TinyGSM, MetaMathQA and two filtered subsets for fine-tuning; then the course's fixed RL problems.
2. **Tokenizer**: the course's fixed one.
3. **Pretraining**: depth 14, context 1,024, 3,750 steps of 512 × 1,024 tokens (1.97 B tokens), mixture
   FineWeb / FineMath / CodeParrot 0.5 / 0.3 / 0.2.
4. **Fine-tuning ("G2+P4")**: one pass over the mixture (1,999 steps), with calculator loss masks, saving every 437
   steps.
5. **Averaging ("W1311")**: the uniform average of fine-tuning steps 1,311 and 1,999 ([scripts/soup.py](scripts/soup.py));
   it trains nothing, and the ledger counts the run once.
6. **RL**: the course's fixed pipeline, 6 × 10⁷ tokens of math problems, none of code.
7. **Packaging and evaluation**: `submission/` with the data card, then `results/rl_final.json`, evaluated like the
   graders do.

On 4 L40S, from scratch, the runner took 225 minutes: data 48, pretraining 92, fine-tuning 28, RL 55, the rest a few
minutes ([results/fresh1-log.txt](results/fresh1-log.txt)). Other GPU counts work (`NPROC` must divide 16 for RL; pretraining and
fine-tuning use the same count, since fine-tuning continues the pretraining optimizer), but every count, like every
repeat, changes the bf16 numerics: a rebuilt model is expected within the spread above (53.61 ± 3.89), not at 59.62.

What has been checked: `tests/test_runner.py` runs the runner with stand-in launchers and checks every command, its
arguments and their order; the submitted model's ledger names exactly the sources of `configs/data/final.json` and the
fixed RL problems, with the same specs and fingerprints as its data manifest
([results/submission_data_manifest.json](results/submission_data_manifest.json)). And the runner ran once, from
scratch, as above: a fresh clone of commit 92c966b, an empty `$NANOCHAT_BASE_DIR`, 4 L40S (job fresh1,
[results/fresh-test-fresh1.txt](results/fresh-test-fresh1.txt)). No manual step; its ledger has the submitted model's
pretraining and fine-tuning FLOPs exactly and the same fingerprint for all 10 data sources; RL stopped at its
6 × 10⁷ sampled tokens after 1,147 steps instead of 1,134 (97.94 % of B in all, against 97.93 %); its package lists the
10 sources with no data problem and is within budget. It scored 51.67 (fine-tuned 40.78, averaged 42.40): one run of
the recipe, within its spread.

## Data

All training data comes from the course catalog and is built by `scripts/prepare_data.py`. Two fine-tuning sources
are subsets chosen by rule-based filters ([post_filters.py](post_filters.py)), which only select whole documents; no
text is generated, rewritten or scored by a model. The validation suite is used only to evaluate and choose models.
Counts from the data manifest of the submitted model; "decontaminated" is what the pipeline dropped for sharing a
13-word sequence (8 words for short questions) with the validation suite:

| Source | Use | Training documents | Decontaminated |
|---|---|---:|---:|
| fineweb (FineWeb sample-10BT, 4 shards) [2] | pretraining, weight 0.5 | 4,182,360 | 0 |
| finemath (FineMath-4+, 5 shards) [3] | pretraining, weight 0.3 | 521,398 | 2 |
| codeparrot (codeparrot-clean, 4 shards) [4] | pretraining, weight 0.2 | 191,265 | 0 |
| gsm8k (GSM8K train) [5] | fine-tuning, 2 epochs | 7,100 | 0 |
| mbpp (MBPP train, prompt and validation splits) [6] | fine-tuning, 8 epochs | 446 | 5 |
| tinygsm_all (TinyGSM, first shard) [7] | fine-tuning, 2 epochs | 679,132 | 1 |
| metamathqa (MetaMathQA, GSM8K part) [8] | fine-tuning, 2 epochs | 233,209 | 0 |
| tinygsm_change (`post_filters:tinygsm_change`) | fine-tuning, 32 epochs | 316 | 0 |
| pyfunc (SmolTalk [3], `post_filters:python_function`) | fine-tuning, 4 epochs | 42,294 | 1 |
| gsm8k (the course's fixed RL problems) | RL, math | 7,098 | 2 |

`tinygsm_change` keeps the TinyGSM problems that ask for a change ("... now has 212. How many did he buy?"), a
python_math problem type our models often missed; `pyfunc` keeps SmolTalk answers whose code is one short top-level
Python function, the shape of mbpp_easy. How each source is used: [configs/data_card.json](configs/data_card.json).

## How we got here

Every study ran on 4 L40S GPUs; [experiments/README.md](experiments/README.md) lists each job with its commit and
command, and [results/](results/) holds the evaluation of every model they trained. In order:

1. The starter kit's baseline (depth 12, FineWeb): 5.27 ([results/d12_baseline.json](results/d12_baseline.json)).
2. Screens at depth 12 of fine-tuning data and of the pretraining mixture and length: a math-and-code pretraining
   mixture, and fine-tuning on GSM8K, MBPP, TinyGSM and MetaMathQA.
3. Model size at a similar budget (depth 12, 14, 16, 18): depth 14.
4. Calculator loss masks ([nanochat/sft_masks.py](nanochat/sft_masks.py)): the model is not trained to write the
   results of calculations, so it calls the calculator.
5. Code and math data: the filtered sources above, and the epochs of GSM8K (2) and Python functions (4).
6. RL: math tokens help, code tokens did not; 6 × 10⁷ tokens.
7. Checkpoint averaging within one fine-tuning run [9, 10]: W1311 beats plain RL from the final fine-tuning step by
   +1.69 points on average (standard error 0.54, better in 8 of 9 paired runs, first RL draws;
   `experiments/analysis/recipe_spread.py`).
8. Final candidates: repeats of the recipe, from which we picked the best by hand on the validation suite.

The report ([report/report.pdf](report/report.pdf)) describes each decision with its controlled comparison and
noise level.

## What we changed and added

Compared with the starter kit (branch `upstream`); none of the course's fixed files is changed
(`bash tools/check_fixed_files.sh`):

| Path | What |
|---|---|
| `runs/experiment.sh` | The runner: rebuilds the submitted model from scratch, end to end |
| `configs/data/final.json`, `configs/data_card.json` | The submitted model's data sources, and how each is used |
| `post_filters.py` | Selection filters for the data pipeline (rule-based) |
| `scripts/chat_sft.py`, `nanochat/sft_masks.py` | Fine-tuning loss masks: `--calc-mask` (results of calculations), `--open-mask` (MetaMathQA openings that name an unknown); also `--tool-weight` and `--stop-weight` (loss weights; not used by the final model) |
| `scripts/soup.py` | Uniform average of checkpoints, with the ledger of the runs they come from (a run counted once) |
| `experiments/` | The tooling of every study, its variants and averages files, and the index of every job |
| `results/` | The official evaluation of every model of the studies, and the error analyses |
| `report/` | The report (`report.pdf`), its LaTeX source, and `make_report_data.py`, which computes every table, figure and number of the report from `results/` |
| `configs/data/` (other files) | The data configs of the studies |
| `tests/` | Unit tests: filters, averaging, and a dry run of the runner |
| `tools/`, `.githooks/`, `.github/` | Checks: fixed files unchanged, no large files or secrets |
| `requirements.txt` | The locked environment as a pip pin list (exported from `uv.lock`) |
| `TEAM.md` | How we work in this repository |

## Tests and checks

From the repository root, in the project's environment (`uv sync --extra cpu` is enough; no GPU needed):

```bash
python -m unittest tests.test_runner tests.test_post_filters tests.test_soup
bash tools/check_fixed_files.sh
python experiments/analysis/recipe_spread.py
python -m scripts.check_flops --depth 14
```

The last one checks the FLOP estimates of our architecture (the starter's model code, unchanged, at depth 14 with full
attention): training and decode match the measured FLOPs exactly, prefill within 1.9 %
([results/check_flops.txt](results/check_flops.txt)). At our training context (`--max-seq-len 1024`) the prefill line
is off by 6.8 %, over the 5 % tolerance, as it is for the starter baseline's depth-12 model at the same context (7.3 %):
the course's prefill estimate counts causal attention (each token attends to the ones before it), while the check
computes the whole attention matrix on CPU. The ledger uses that estimate only for the prompts of RL rollouts, and all
the rollouts of the from-scratch run together are 1.7 × 10¹⁶ FLOPs, 0.6 % of B
([results/fresh-test-fresh1.txt](results/fresh-test-fresh1.txt), `rollout_flops`); pretraining and fine-tuning are
counted with the training estimate.

The report's tables, figures and numbers are regenerated from `results/` (needs `matplotlib`), then compiled:

```bash
python report/make_report_data.py
latexmk -pdf -cd report/report.tex
```

## Use of AI tools

LLM models were used to help debug and review the code.

## References

1. A. Karpathy. nanochat. 2025. <https://github.com/karpathy/nanochat>
2. G. Penedo et al. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. NeurIPS 2024 Datasets
   and Benchmarks. [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)
3. L. Ben Allal et al. SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model. 2025 (FineMath,
   SmolTalk). [arXiv:2502.02737](https://arxiv.org/abs/2502.02737)
4. CodeParrot. codeparrot-clean. <https://huggingface.co/datasets/codeparrot/codeparrot-clean>
5. K. Cobbe et al. Training Verifiers to Solve Math Word Problems. 2021 (GSM8K).
   [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
6. J. Austin et al. Program Synthesis with Large Language Models. 2021 (MBPP).
   [arXiv:2108.07732](https://arxiv.org/abs/2108.07732)
7. B. Liu et al. TinyGSM: achieving >80% on GSM8k with small language models. 2023.
   [arXiv:2312.09241](https://arxiv.org/abs/2312.09241)
8. L. Yu et al. MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models. ICLR 2024.
   [arXiv:2309.12284](https://arxiv.org/abs/2309.12284)
9. M. Wortsman et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing
   inference time. ICML 2022. [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)
10. X. Dang et al. Weight Ensembling Improves Reasoning in Language Models. COLM 2025.
    [arXiv:2504.10478](https://arxiv.org/abs/2504.10478)
