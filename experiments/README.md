# Experiments

Every study behind the report, with the tools that ran it. Each job ran as one Slurm job on 4 L40S GPUs of the
course cluster, from the repository root, with

```bash
export NPROC=4 WANDB_RUN=dummy TAG=<job name>
```

followed by the job's command from the tables below. `TAG` names the job's runs, `NPROC` is the GPU count (fine-tuning
needs the pretraining's GPU count, because it continues the pretraining optimizer, whose state is saved per GPU),
and `WANDB_RUN=dummy` keeps W&B off (set it to anything else to log every run under its own name).

## Outputs and names

| What | Where |
|---|---|
| Official evaluation of every model (`scripts/evaluate.py`) | `results/<run>.json` |
| Error analysis: summary, and one line per problem with the raw completion | `results/errors-<run>.txt`, `analysis/<run>.jsonl` |
| Per-study digests (calculator use, python_math problem types, negative answers, split halves) | `results/digest-<job>.txt` and other `results/*-<job>.txt` |
| Checkpoints | `$NANOCHAT_BASE_DIR/{base,chatsft,chatrl}_checkpoints/<tag>/` |

Run names: `<job>-<variant>-r<repeat>` for fine-tuning runs, `<job>-<name>` for averages, `<job>-<start>-<math tokens>`
for RL runs (their checkpoints every 100 or 50 steps are evaluated as `<run>-step<NNNNNN>`), `start-<start>` for the
evaluation of an RL run's start model. Repeats of a variant differ only through GPU numerics (every run uses the same
seed), so their spread is the noise of one run.

## Tools

| File | What it does |
|---|---|
| `sft_batch.sh BASE VARIANTS [REPEATS] [options]` | A fine-tuning study: every variant of a variants file (`configs/sft_*.txt`, one `name mixture [options]` line each), REPEATS times, each evaluated |
| `calc_study.sh BASE VARIANTS [REPEATS] [DATA_CONFIG]` | The same, after building a data config's extra sources, then the error analysis of every run and a calculator digest |
| `soup_batch.sh SOUPS [sft\|rl]` | Checkpoint averages (`configs/soups_*.txt`, one `name reference ingredient...` line each) with `scripts/soup.py`, each evaluated |
| `rl_run.sh START MATH CODE [options]` | RL (the course's fixed `scripts/chat_rl.py`) from a fine-tuned checkpoint; evaluates the start, every saved RL checkpoint and the end, with error analyses |
| `rl_series.sh START:MATH[:EVERY[:CODE]]...` | Several RL runs in one job, then one calculator digest |
| `rl_top.sh`, `rl_soup_top.sh`, `rl_best.sh`, `rl_final.sh` | RL from the best fine-tuned runs (by official score), from the averages of the best runs, from the best version of some studies, or with code tokens only if a paired test showed they help |
| `top_runs.py`, `rank_versions.py`, `best_checkpoint.py`, `pick_best.py`, `code_or_math.py`, `final_candidate.py` | The selections those jobs made, from `results/` (each prints its ranking) |
| `errors.sh MODEL...`, `evalsave.sh GROUPS` | Error analyses of given models; per-problem outputs of repeats and their split-half analysis |
| `analysis/error_analysis.py` | Generates exactly like `scripts/evaluate.py` (same score) and sorts every problem into outcome types per subset |
| `analysis/calc_digest.py`, `analysis/arith_signs.py`, `analysis/pymath_types.py` | Calculator use by arithmetic problem type; answers to problems with a negative result; python_math by problem type |
| `analysis/split_half.py` | How much of the difference between repeats of one recipe is real (problems split at random into halves) |
| `analysis/results_table.py results/*.json` | A table of official scores, repeats averaged per variant |
| `analysis/probe_filters.py $NANOCHAT_BASE_DIR [tinygsm\|negative\|code]` | What the selection filters of `post_filters.py` keep, before building anything (CPU) |

The data configs of the studies are in `configs/data/` (`sft_sources.json`: the full TinyGSM, MetaMathQA and Magicoder
under names of their own; `sft_filtered*.json`: subsets chosen by `post_filters.py`). `calc_study.sh` builds the one it
is given; sources already built are not rebuilt.

## Reproducing a job

Check out the commit the job ran at (column "Commit"). Later commits only add options that are off by default, with
one exception: 1c75d00 extends what `--calc-mask=2` masks (text answers without code), so calc2 and rl-calc1 match only
at their own commit. Then build the data of `configs/data/final.json` and `configs/data/sft_sources.json` (and the job's own data config, if it
has one), have the job's base checkpoints (the pretraining jobs below make them), then run its command. The variants
and averages files explain, in their comments, the question each study asked and what the earlier results were.
The submitted model is rebuilt by `runs/experiment.sh` alone; this folder is for the studies that chose its recipe.

## Jobs, in the order of the decisions they informed

### Baseline and data

The starter kit's baseline on 4 GPUs, and the data of every later study.

| Job | Commit | Command (with `TAG` = the job name) |
|---|---|---|
| baseline-d12 | 983b90f | `TAG=d12_baseline bash runs/baseline.sh` (the starter kit's baseline, with the runner's default tag) |
| sft-rerun-2 | 983b90f | `SKIP_PRETRAIN=1 TAG=d12_baseline SFT_TAG=sft-rerun-2 bash runs/baseline.sh` (the baseline's fine-tuning again, from the same base) |
| eval-baseline-again | 983b90f | `torchrun --standalone --nproc_per_node=$NPROC -m scripts.evaluate -- --model sft:d12_baseline --output results/eval-baseline-again.json` |
| errors-baseline | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC"; $launch -m scripts.evaluate -- --model sft:d12_baseline --output results/eval3-d12_baseline.json && $launch experiments/analysis/error_analysis.py --model sft:d12_baseline --out analysis/d12_baseline.jsonl --summary results/errors-d12_baseline.txt && $launch experiments/analysis/error_analysis.py --model sft:sft-rerun-2 --out analysis/sft-rerun-2.jsonl --summary results/errors-sft-rerun-2.txt` |
| data-mathcode | 983b90f | `python -m scripts.prepare_data --config configs/data/example_math_code.json --only fineweb,finemath,codeparrot && python -m scripts.prepare_data --config configs/data/sft_sources.json && python -m scripts.prepare_data --rl` |

### Fine-tuning data screens on d12

Mixtures, sizes and settings of fine-tuning, each variant repeated (`experiments/configs/sft_study_*.txt`); RL pilots.

| Job | Commit | Command (with `TAG` = the job name) |
|---|---|---|
| study1 | 983b90f | `bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_study_1.txt 2` |
| errors-study1 | 983b90f | `for m in study1-nosmol-r1 study1-mmqa100-r1 study1-tg300k-r1; do torchrun --standalone --nproc_per_node=$NPROC experiments/analysis/error_analysis.py --model sft:$m --out analysis/$m.jsonl --summary results/errors-$m.txt; done` |
| study2 | 983b90f | `bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_study_2.txt 2` |
| rl-pilot-1 | 983b90f | `bash experiments/rl_run.sh d12-mathcode 1e7 1e7 --save-every 50` |
| rl-s2best-1 | 983b90f | `bash experiments/rl_run.sh study2-tgall-mmqa2-nosmol-r2 1e7 1e7 --save-every 50` |
| rl-s2best-math | 983b90f | `bash experiments/rl_run.sh study2-tgall-mmqa2-nosmol-r2 2e7 0 --save-every 50` |
| study3 | 983b90f | `bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_study_3.txt 2` |
| errors-study3 | 983b90f | `for m in study3-gsm16-r1 study3-gsm64-r1 study3-b128-r1 study3-mmqa4-r1; do torchrun --standalone --nproc_per_node=$NPROC experiments/analysis/error_analysis.py --model sft:$m --out analysis/$m.jsonl --summary results/errors-$m.txt; done` |
| rl-s3best-1 | 983b90f | `best=$(python experiments/best_checkpoint.py study3) \|\| { echo "== study3 has no results"; exit 1; }; echo "== best of study3: $best"; bash experiments/rl_run.sh "$best" 1e7 1e7 --save-every 50` |
| study4 | 983b90f | `python -m scripts.prepare_data --config configs/data/sft_filtered.json && bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_study_4.txt 2` |
| study5 | 983b90f | `bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_study_5.txt 2` |
| study6 | 983b90f | `python -m scripts.prepare_data --config configs/data/sft_filtered_2.json && bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_study_6.txt 2; bash experiments/errors.sh sft:study6-tg2b256-r1 sft:study6-tg3-r1 sft:study6-tg2fwd-r1` |
| study7 | 983b90f | `bash experiments/sft_batch.sh study3-tg2-r1 experiments/configs/sft_study_7.txt 2 --source=sft --unembedding-lr=0.008; bash experiments/errors.sh sft:study7-g4-r1 sft:study7-g4m8-r1 sft:study7-g16m8-r1 sft:study7-g4m8lr02-r1 sft:study4-allshort-r1 sft:study4-gshort128-r1` |
| study8 | 983b90f | `bash experiments/sft_batch.sh d12-mathcode-2x experiments/configs/sft_study_8.txt 2` |
| study9 | 983b90f | `bash experiments/sft_batch.sh study3-tg2-r1 experiments/configs/sft_study_9.txt 2 --source=sft --unembedding-lr=0.008; bash experiments/errors.sh sft:study9-rtg-r1 sft:study9-rtgmf-r1 sft:study9-rtgmf04-r1 sft:study9-rsgmf-r1` |
| study10 | 983b90f | `bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_study_10.txt 2` |
| study11 | 983b90f | `bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_study_11.txt 2` |
| study12 | 983b90f | `bash experiments/sft_batch.sh d12_baseline experiments/configs/sft_study_12.txt 2` |
| soup1 | 983b90f | `bash experiments/soup_batch.sh experiments/configs/soups_1.txt` |
| evalsave1 | 983b90f | `bash experiments/errors.sh sft:soup1-fw-x2; bash experiments/evalsave.sh experiments/configs/evalsave_1.txt` |

### Pretraining mixture, length and model size

d12 bases with other mixtures, lengths and learning-rate ends, then d14, d16 and d18 at a similar budget; each base fine-tuned with the same recipe (`sft_tg2b256.txt`).

| Job | Commit | Command (with `TAG` = the job name) |
|---|---|---|
| d12-mathcode | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=2520 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && $launch scripts.chat_sft -- --model-tag=$TAG --output-tag=$TAG --mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 --device-batch-size=32 --val-every=0 --save-every=25 --run=$WANDB_RUN && $launch scripts.evaluate -- --model sft:$TAG --output results/$TAG.json` (the baseline's pretraining and fine-tuning with the math and code mixture) |
| d12-mathcode-2x | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=5040 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && $launch scripts.chat_sft -- --model-tag=$TAG --mixture=gsm8k:4,mbpp:8,tinygsm_all:1,metamathqa:2 --device-batch-size=32 --val-every=0 --save-every=-1 --run=$WANDB_RUN && $launch scripts.evaluate -- --model sft:$TAG --output results/$TAG.json` |
| rl-d12x2-1 | 983b90f | `bash experiments/rl_run.sh d12-mathcode-2x 1e7 1e7 --save-every 50` |
| d12-half | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=1260 --batch-size=512 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/sft_batch.sh $TAG experiments/configs/sft_tg2b256.txt 2` |
| d12-quarter | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=630 --batch-size=512 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/sft_batch.sh $TAG experiments/configs/sft_tg2b256.txt 2` |
| d12-math60 | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=fineweb:0.2,finemath:0.6,codeparrot:0.2 --num-iterations=2520 --batch-size=512 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/sft_batch.sh $TAG experiments/configs/sft_tg2b256.txt 3; bash experiments/errors.sh sft:$TAG-tg2b256-r1` |
| d12-code40 | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=fineweb:0.3,finemath:0.3,codeparrot:0.4 --num-iterations=2520 --batch-size=512 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/sft_batch.sh $TAG experiments/configs/sft_tg2b256.txt 3; bash experiments/errors.sh sft:$TAG-tg2b256-r1` |
| d12-control | 983b90f | `bash experiments/sft_batch.sh d12-mathcode experiments/configs/sft_tg2b256.txt 2` |
| d12-flr08 | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=2520 --batch-size=512 --device-batch-size=32 --final-lr-frac=0.8 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/sft_batch.sh $TAG experiments/configs/sft_tg2b256.txt 3; bash experiments/errors.sh sft:$TAG-tg2b256-r1` |
| d12x2-seeds | 983b90f | `bash experiments/sft_batch.sh d12-mathcode-2x experiments/configs/sft_tg2b256.txt 4` |
| d14-mathcode | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=14 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=3750 --batch-size=512 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/sft_batch.sh $TAG experiments/configs/sft_tg2b256.txt 2` |
| d14-seeds | 983b90f | `bash experiments/sft_batch.sh d14-mathcode experiments/configs/sft_tg2b256.txt 2; bash experiments/errors.sh sft:d14-mathcode-tg2b256-r1` |
| d14-seeds2 | 983b90f | `bash experiments/sft_batch.sh d14-mathcode experiments/configs/sft_tg2b256.txt 4` |
| d16-mathcode | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=16 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=2400 --batch-size=512 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/sft_batch.sh $TAG experiments/configs/sft_tg2b256.txt 2` |
| d16-seeds | 983b90f | `bash experiments/sft_batch.sh d16-mathcode experiments/configs/sft_tg2b256.txt 2; bash experiments/errors.sh sft:d16-mathcode-tg2b256-r1` |
| d18-mathcode | 983b90f | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=18 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=1520 --batch-size=512 --device-batch-size=16 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/sft_batch.sh $TAG experiments/configs/sft_tg2b256.txt 2 --device-batch-size=16` |
| d14b | 9d34efd | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=14 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=3750 --batch-size=512 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/calc_study.sh $TAG experiments/configs/sft_code_4.txt 2 && bash experiments/rl_series.sh $TAG-m2openc-r1:4e7:100 $TAG-m2openc-r2:4e7:100` |
| d14c | 9d34efd | `launch="torchrun --standalone --nproc_per_node=$NPROC -m"; $launch scripts.base_train -- --depth=14 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/example_math_code.json --num-iterations=3750 --batch-size=512 --device-batch-size=32 --model-tag=$TAG --run=$WANDB_RUN && bash experiments/calc_study.sh $TAG experiments/configs/sft_code_5.txt 2 && bash experiments/rl_series.sh $TAG-m2opencw1-r1:4e7:100 $TAG-m2opencw1-r2:4e7:100` |

### Calculator loss masks and stopping

Which computed numbers to leave out of the loss (`--calc-mask`, `--open-mask`, `--tool-weight`, `--stop-weight`), and RL from the best versions.

| Job | Commit | Command (with `TAG` = the job name) |
|---|---|---|
| calc1 | 12e1f2a | `bash experiments/sft_batch.sh d14-mathcode experiments/configs/sft_calc_1.txt 3; bash experiments/errors.sh sft:$TAG-{calcmask,calcmaskw5,calcmaskw20}-r{1,2,3}` |
| rl-calc1 | 791c17f | `for w in w20 w5; do TAG=rl-calc1-$w bash experiments/rl_run.sh calc1-calcmask$w-r1 2e7 0 --save-every 50; done; python experiments/analysis/calc_digest.py analysis/rl-calc1-*.jsonl analysis/start-calc1-*.jsonl > results/digest-$TAG.txt` |
| calc2 | 791c17f | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_calc_2.txt 3` |
| calc4 | 1c75d00 | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_calc_4.txt 2 configs/data/sft_filtered_4.json` |
| calc5 | 1c75d00 | `python experiments/pick_best.py 2 calc2:experiments/configs/sft_calc_2.txt calc4:experiments/configs/sft_calc_4.txt > results/calc5-followup.txt && bash experiments/calc_study.sh d14-mathcode results/calc5-followup.txt 3` |
| rl2 | 1c75d00 | `bash experiments/rl_series.sh calc5-plain-r1:2e7:50 calc5-plain-r1:4e7:100 calc2-m2open-r2:2e7:50` |
| stop1 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_stop_1.txt 3` |
| abl1 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_abl_1.txt 3; bash experiments/rl_series.sh abl1-none-r1:2e7:100` |

### Code and math data, RL dose

Filtered TinyGSM and Python-function sources, GSM8K doses, negative answers; RL with and without code tokens.

| Job | Commit | Command (with `TAG` = the job name) |
|---|---|---|
| code1 | 983b90f | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_1.txt 3 configs/data/sft_filtered_5.json; python experiments/analysis/pymath_types.py analysis/$TAG-*.jsonl > results/pymath_types-$TAG.txt` |
| code3 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_3.txt 3; python experiments/analysis/pymath_types.py analysis/$TAG-*.jsonl > results/pymath_types-$TAG.txt` |
| code4 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_4.txt 3; python experiments/analysis/pymath_types.py analysis/$TAG-*.jsonl > results/pymath_types-$TAG.txt; bash experiments/rl_series.sh code4-m2openc-r1:4e7:100 code4-m2openc-r2:4e7:100 code4-m2openc-r3:4e7:100` |
| rl4 | 9d34efd | `bash experiments/rl_series.sh calc5-m2open-r1:2e7:100 calc5-m2open-r3:2e7:100 calc2-m2open-r1:2e7:100 calc5-plain-r2:2e7:100 calc5-plain-r3:2e7:100` |
| rl5 | 9d34efd | `bash experiments/rl_series.sh calc2-m2open-r2:4e7:100 calc2-m2open-r2:8e7:200 calc5-plain-r1:8e7:200` |
| rl6 | 9d34efd | `bash experiments/rl_series.sh code3-m2openc-r1:2e7:100 code3-m2openc-r2:2e7:100 code3-m2openc-r3:2e7:100` |
| rl7 | 9d34efd | `bash experiments/rl_series.sh calc2-m2open-r1:4e7:100 calc5-m2open-r3:4e7:100 calc2-m2open-r2:4e7:100:1e7` |
| rl8 | 9d34efd | `bash experiments/rl_series.sh code3-m2openc-r1:4e7:100 code3-m2openc-r2:4e7:100 code3-m2openc-r3:4e7:100` |
| rl9 | 9d34efd | `bash experiments/rl_series.sh code3-m2openc-r1:4e7:100:1e7 code3-m2openc-r2:4e7:100:1e7 code4-m2openc-r1:4e7:100:1e7` |
| code5 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_5.txt 3; bash experiments/rl_series.sh code5-m2opencw1-r1:4e7:100 code5-m2opencw1-r2:4e7:100 code5-m2opencw1-r3:4e7:100` |
| neg1 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_neg_1.txt 2 configs/data/sft_filtered_6.json; bash experiments/rl_series.sh neg1-neg20-r1:4e7:100 neg1-neg60-r1:4e7:100; python experiments/analysis/arith_signs.py analysis/neg1-*.jsonl analysis/start-neg1-*.jsonl analysis/rl8-*.jsonl analysis/start-code3-*.jsonl analysis/code4-*.jsonl analysis/start-code4-*.jsonl > results/arith_signs-$TAG.txt` |
| code6 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_6.txt 2 configs/data/sft_filtered_7.json; bash experiments/rl_series.sh code6-pyf2-r1:4e7:100 code6-pyf1-r1:4e7:100` |
| code7 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_7.txt 2 configs/data/sft_filtered_7.json; bash experiments/rl_series.sh code7-gp4-r1:4e7:100 code7-gp4-r2:4e7:100` |
| code8 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_7.txt 3 configs/data/sft_filtered_7.json; bash experiments/rl_series.sh code8-gp4-r1:4e7:100 code8-gp4-r2:4e7:100 code8-gp4-r3:4e7:100` |
| code9 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_9.txt 3 configs/data/sft_filtered_7.json; bash experiments/rl_series.sh code9-gp6-r1:4e7:100 code9-gp6-r2:4e7:100 code9-gp6-r3:4e7:100` |
| combo2 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_combo_2.txt 2 configs/data/sft_filtered_7.json; bash experiments/soup_batch.sh experiments/configs/soups_combo_2.txt sft; bash experiments/rl_series.sh combo2-gp2-r1:4e7:100 combo2-wise-r1:4e7:100 combo2-gp2-r2:4e7:100 combo2-wise-r2:4e7:100` |
| combo3 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_combo_3.txt 2 configs/data/sft_filtered_7.json; bash experiments/soup_batch.sh experiments/configs/soups_combo_3.txt sft; bash experiments/rl_series.sh combo3-p2-r1:4e7:100 combo3-wise-r1:4e7:100 combo3-p2-r2:4e7:100 combo3-wise-r2:4e7:100` |
| combo4 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_combo_4.txt 2 configs/data/sft_filtered_7.json; bash experiments/soup_batch.sh experiments/configs/soups_combo_4.txt sft; bash experiments/rl_series.sh combo4-p4-r1:4e7:100 combo4-wise-r1:4e7:100 combo4-p4-r2:4e7:100 combo4-wise-r2:4e7:100` |
| dose1 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_gsm_1.txt 2; bash experiments/rl_series.sh dose1-gsm1-r1:4e7:100 dose1-gsm1-r2:4e7:100 dose1-gsm2-r1:4e7:100 dose1-gsm2-r2:4e7:100` |
| neg2 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_neg_2.txt 2 configs/data/sft_filtered_6.json; bash experiments/rl_series.sh neg2-gpn20-r1:4e7:100 neg2-gpn60-r1:4e7:100 neg2-gpn20-r2:4e7:100 neg2-gpn60-r2:4e7:100` |

### Candidates and checkpoint averaging

Repeats of the final fine-tuning recipe (G2+P4, `sft_code_7.txt`), RL from the best runs, and averages of checkpoints (`experiments/configs/soups_*.txt`).

| Job | Commit | Command (with `TAG` = the job name) |
|---|---|---|
| cand1 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_5.txt 3; bash experiments/rl_series.sh cand1-m2opencw1-r1:4e7:100 cand1-m2opencw1-r2:4e7:100 cand1-m2opencw1-r3:4e7:100` |
| cand2 | 9d34efd | `bash experiments/calc_study.sh d14b experiments/configs/sft_code_5.txt 3; bash experiments/rl_series.sh cand2-m2opencw1-r1:4e7:100 cand2-m2opencw1-r2:4e7:100 cand2-m2opencw1-r3:4e7:100` |
| cand3 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_5.txt 3; bash experiments/rl_series.sh cand3-m2opencw1-r1:4e7:100 cand3-m2opencw1-r2:4e7:100 cand3-m2opencw1-r3:4e7:100` |
| soup2 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_2.txt rl` |
| wise1 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_wise_1.txt 2; bash experiments/soup_batch.sh experiments/configs/soups_wise_1.txt sft; bash experiments/rl_series.sh wise1-m2opencw1-r1:4e7:100 wise1-wise-r1:4e7:100 wise1-half-r1:4e7:100 wise1-m2opencw1-r2:4e7:100 wise1-wise-r2:4e7:100` |
| wise2 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_wise_2.txt 2; bash experiments/soup_batch.sh experiments/configs/soups_wise_2.txt sft; bash experiments/rl_series.sh wise2-m2opencw1-r1:4e7:100 wise2-wise-r1:4e7:100 wise2-m2opencw1-r2:4e7:100 wise2-wise-r2:4e7:100` |
| cand10 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_7.txt 6 configs/data/sft_filtered_7.json; bash experiments/rl_top.sh 2 4e7 100` |
| late1 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_late_1.txt sft; bash experiments/rl_series.sh late1-s1748-r1:4e7:100 late1-s1748-r2:4e7:100 late1-s1748-r3:4e7:100 late1-s1748-r4:4e7:100` |
| crl1 | 9d34efd | `bash experiments/rl_top.sh 2 4e7 100 cand10 1e7; bash experiments/rl_series.sh code7-gp4-r1:4e7:100:1e7` |
| cand13 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_7.txt 6 configs/data/sft_filtered_7.json` |
| fin1 | 9d34efd | `bash experiments/rl_final.sh 2 4e7 cand13 crl1 cand10,code7 1e7` |
| mild1 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_mild_1.txt sft; bash experiments/rl_series.sh mild1-w1311-r1:4e7:100 mild1-w1311-r2:4e7:100 mild1-w1311-r3:4e7:100 mild1-w1311-r4:4e7:100` |
| mild2 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_mild_2.txt sft; bash experiments/rl_series.sh mild1-w1311-r2:4e7:100 mild1-w1311-r3:4e7:100 mild1-w1311-r4:4e7:100 mild2-w1311-r5:4e7:100 mild2-w1311-r6:4e7:100 mild2-w1311-r7:4e7:100 mild2-w1311-r8:4e7:100 mild2-w1311-r9:4e7:100` |
| mild4 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_mild_4.txt sft; bash experiments/rl_series.sh mild4-w1311-r1:4e7:100 mild4-w1311-r2:4e7:100 mild4-w1311-r3:4e7:100 mild4-w1311-r4:4e7:100 mild4-w1311-r5:4e7:100 mild4-w1311-r6:4e7:100 mild4-w1311-r7:4e7:100 mild4-w1311-r8:4e7:100` |
| soup3 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_3.txt sft; bash experiments/rl_series.sh soup3-t3-r1:4e7:100 soup3-t3-r2:4e7:100 soup3-t3-r3:4e7:100 mild1-w1311-r3:4e7:100 soup3-t4-r1:4e7:100 soup3-t4-r2:4e7:100 soup3-t4-r3:4e7:100` |
| rep1 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_rep_1.txt sft; bash experiments/rl_series.sh rep1-c3-r1:4e7:100 rep1-c3-r2:4e7:100 rep1-c3-r3:4e7:100 rep1-c3-r4:4e7:100 rep1-c8-r1:4e7:100 rep1-c8-r2:4e7:100` |
| rep2 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_rep_2.txt sft; bash experiments/rl_series.sh rep2-c3-r5:4e7:100 rep2-c3-r6:4e7:100 rep2-c3-r7:4e7:100 rep2-c3-r8:4e7:100 rep2-c1-r1:4e7:100 rep2-c1-r2:4e7:100` |
| tok1 | 9d34efd | `bash experiments/soup_batch.sh experiments/configs/soups_tok_1.txt sft; bash experiments/rl_series.sh tok1-c3-r1:6e7:100 tok1-c3-r2:6e7:100 tok1-c3-r3:6e7:100 tok1-c3-r4:6e7:100 tok1-c3-r5:6e7:100` |
| cand15 | 9d34efd | `bash experiments/calc_study.sh d14-mathcode experiments/configs/sft_code_7.txt 8 configs/data/sft_filtered_7.json; bash experiments/soup_batch.sh experiments/configs/soups_cand_15.txt sft` |
| fin2 | 9d34efd | `bash experiments/rl_soup_top.sh 3 6e7 100 cand15 gp4 w1311` |

### Reproduction

The runner alone, from scratch: a fresh clone at the runner's commit, with the environment that the runner builds and
an empty `$NANOCHAT_BASE_DIR`, so every source was downloaded and built again. Its final model is `fresh1-rl_final`
(the runner's `results/rl_final.json`). After the runner, the job evaluated the fine-tuned model and its average like
the final model (`torchrun ... -m scripts.evaluate -- --model sft:sft_g2p4`, then `sft:sft_g2p4_avg`). It also
packaged the submitted model with `scripts/make_submission.py`, the runner and the data card of this commit, as for the
release, and evaluated the package the way the graders run it, one process on one GPU (`python -m scripts.evaluate
--submission submission`, the default batch of 256): `fresh1-pick-package`. The ledger and data facts it printed:
`results/fresh-test-fresh1.txt`; the runner's log: `results/fresh1-log.txt`.

| Job | Commit | Command |
|---|---|---|
| fresh1 | 92c966b | `NPROC=4 bash runs/experiment.sh` (a fresh clone, `$NANOCHAT_BASE_DIR` empty) |
