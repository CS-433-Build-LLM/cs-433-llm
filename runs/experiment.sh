#!/bin/bash
# =============================================================================
# CS-433 Project 2: the EXPERIMENT RUNNER. It rebuilds the submitted model from scratch, end to end:
#
#   data (catalog sources, selection filters, fixed RL problems)  ->  tokenizer (the fixed one)
#   ->  pretraining d14 on FineWeb + FineMath + CodeParrot (0.5 / 0.3 / 0.2)
#   ->  fine-tuning on GSM8K, MBPP, TinyGSM, MetaMathQA and two filtered subsets, with calculator loss masks,
#       saving every 437 steps
#   ->  the uniform average of fine-tuning steps 1311 and 1999 (one run, counted once in the ledger)
#   ->  RL (the course's fixed pipeline) on 6e7 math tokens, no code tokens
#   ->  the submission directory  ->  its evaluation on the validation suite, as the graders run it
#
# Budget: about 98% of B = 3e18 FLOPs (pretraining ~75%, fine-tuning ~20%, RL ~3%; C_data = 0).
# Wall clock on 4x L40S: data ~20 min, pretraining ~1 h 40, fine-tuning ~30 min, RL ~1 h, evaluation and
# packaging ~15 min. Fine-tuning warm-starts the pretraining optimizer, whose state is saved per GPU, so both stages
# run on the same NPROC. RL needs a GPU count that divides 16.
#
#   bash runs/experiment.sh                       # 1 GPU
#   NPROC=4 bash runs/experiment.sh               # 4 GPUs on one node (how the submitted model was trained)
#   WANDB_RUN=final bash runs/experiment.sh       # with wandb logging (run `wandb login` first)
#
# Run it from a fresh clone with an empty $NANOCHAT_BASE_DIR. Repeats of the same commands differ by a few points
# of validation score (GPU numerics), so the score of one run is expected within the spread given in README.md.
# =============================================================================
set -e
cd "$(dirname "$0")/.."                # the repository root
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
mkdir -p "$NANOCHAT_BASE_DIR"
if [ $((16 % NPROC)) -ne 0 ]; then
    echo "NPROC=$NPROC: RL needs a number of GPUs that divides 16 (1, 2, 4, 8 or 16)" >&2
    exit 1
fi

# Python environment (uv), from uv.lock
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Data, built with the standard pipeline (dedup, decontamination, manifests), see configs/data/final.json.
# Pretraining: FineWeb (4 shards), FineMath (5 shards), CodeParrot (4 shards). Fine-tuning: GSM8K, MBPP, TinyGSM,
# MetaMathQA, and two subsets chosen by the selection filters of post_filters.py: TinyGSM problems that ask for the
# change ("... now has 212. How many did he buy?") and short Python functions from SmolTalk. Then the fixed RL problems.
python -m scripts.prepare_data --config configs/data/final.json
python -m scripts.prepare_data --rl

# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of FineWeb), the same for every team (CPU)
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Pretraining: d14, context 1024, 3750 steps of 512 x 1024 tokens (~1.97B tokens)
$LAUNCH scripts.base_train $SEP \
    --depth=14 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/example_math_code.json \
    --num-iterations=3750 --batch-size=512 --device-batch-size=32 \
    --model-tag=d14 --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Fine-tuning ("G2+P4"): mixture weights are epochs. Calculator masks (level 2) leave computed numbers in math answers
# out of the loss, so results come from calculator calls; the open mask leaves out MetaMathQA openings that name an
# unknown (nanochat/sft_masks.py). One pass over the mixture takes 1999 steps; a checkpoint every 437 steps.
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=d14 --output-tag=sft_g2p4 \
    --mixture=gsm8k:2,mbpp:8,tinygsm_all:2,metamathqa:2,tinygsm_change:32,pyfunc:4 \
    --device-batch-size=32 --batch-size=256 \
    --calc-mask=2 --open-mask=1 \
    --val-every=0 --save-every=437 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Weight average of fine-tuning step 1311 and the final step (scripts/soup.py). It trains nothing: its ledger is the
# run's own, counted once.
python -m scripts.soup sft_g2p4_avg sft_g2p4:1311 sft_g2p4 --source sft --base d14

# -----------------------------------------------------------------------------
# RL from the average: the course's fixed pipeline (nanochat/rl.py), 6e7 tokens of math problems, none of code
$LAUNCH scripts.chat_rl $SEP \
    --model-tag sft_g2p4_avg --output-tag rl_final \
    --math-tokens 6e7 --code-tokens 0 --save-every 100 \
    --run $WANDB_RUN

# -----------------------------------------------------------------------------
# Package the final RL checkpoint with the data card (configs/data_card.json), then evaluate the package on the
# validation suite like the graders do: greedy decoding, score per subset, full budget report
python -m scripts.make_submission --model rl:rl_final --runner runs/experiment.sh \
    --data-card configs/data_card.json --out submission
$LAUNCH scripts.evaluate $SEP --submission submission --output results/rl_final.json
