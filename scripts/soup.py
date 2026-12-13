"""
Checkpoint averaging ("model soup"): the uniform average of the weights of fine-tuned checkpoints of one base model,
saved as a new checkpoint that the other scripts load like any other (sft:OUT_TAG, or rl:OUT_TAG with --source rl).

    python -m scripts.soup OUT_TAG INGREDIENT [INGREDIENT...] [--source sft|rl] [--base [SOURCE:]TAG]

An ingredient is a checkpoint tag (its last saved step), TAG:STEP (that step) or TAG:STEP+ (every saved step from STEP
on, e.g. the last checkpoints of one RL run). An ingredient list that names a single checkpoint makes a copy of it
under the new name (e.g. an early SFT step, to start RL from it).

The submitted model starts RL from the average of two checkpoints of ONE fine-tuning run, its step 1311 and its final
step (runs/experiment.sh):
    python -m scripts.soup sft_g2p4_avg sft_g2p4:1311 sft_g2p4 --source sft --base d14
The fine-tuning studies also averaged runs of one recipe from one base, RL runs from one SFT checkpoint, and the last
checkpoints of one run (experiments/README.md).

Compute: averaging trains nothing, but the training of every ingredient produced the average's weights. The ledger is
the union of the ingredients' ledger stages (by uid), each run counted once, with its latest ingredient step: a run's
later checkpoints contain its earlier ones, and every save gets new stage uids. So it is the shared pretraining once,
plus every run's fine-tuning up to its latest ingredient: what nanochat.compute.train_flops_by_term counts for it.
The ingredients must share one pretraining stage (one base model); the script refuses otherwise.

--base [SOURCE:]TAG (a base_checkpoints tag, or e.g. sft:TAG, the start of RL runs) also prints how far apart the
ingredients are, relative to their update from that checkpoint: the closer they are, the less the average can change.

Run it from the repository root. It never overwrites an existing checkpoint and prints no file paths.
"""

import os
import re
import sys
import json
import argparse

import torch

from nanochat.common import get_base_dir
from nanochat.compute import ledger_from_meta, train_flops_by_term, TOTAL_BUDGET_FLOPS

DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}


def checkpoint_dir(source, tag):
    return os.path.join(get_base_dir(), DIRS[source], tag)


def saved_steps(source, tag):
    d = checkpoint_dir(source, tag)
    if not os.path.isdir(d):
        sys.exit(f"soup: no {source} checkpoint named {tag}")
    steps = sorted(int(m.group(1)) for f in os.listdir(d) if (m := re.fullmatch(r"model_(\d+)\.pt", f)))
    if not steps:
        sys.exit(f"soup: the {source} checkpoint {tag} has no saved model")
    return steps


def expand(source, spec):
    """'TAG' -> [(TAG, last step)]; 'TAG:STEP' -> [(TAG, STEP)]; 'TAG:STEP+' -> every saved step from STEP on."""
    tag, _, want = spec.partition(":")
    steps = saved_steps(source, tag)
    if not want:
        return [(tag, steps[-1])]
    if not re.fullmatch(r"\d+\+?", want):
        sys.exit(f"soup: cannot read the ingredient {spec} (TAG, TAG:STEP or TAG:STEP+)")
    first = int(want.rstrip("+"))
    chosen = [s for s in steps if s >= first] if want.endswith("+") else [s for s in steps if s == first]
    if not chosen:
        sys.exit(f"soup: the {source} checkpoint {tag} has no step {want} (saved: {', '.join(map(str, steps))})")
    return [(tag, s) for s in chosen]


def load(source, tag, step):
    """(state dict on the CPU, meta) of one saved checkpoint."""
    d = checkpoint_dir(source, tag)
    state = torch.load(os.path.join(d, f"model_{step:06d}.pt"), map_location="cpu")
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}  # as checkpoint_manager does when loading
    with open(os.path.join(d, f"meta_{step:06d}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return state, meta


def stage_uid(stage):
    return stage.get("uid") or repr(sorted(stage.items()))  # as nanochat.compute.train_flops_by_term


def merged_ledger(metas):
    """The union of the ledgers' stages, each stage once (by uid), in order of first appearance."""
    stages, seen = [], set()
    for meta in metas:
        for stage in ledger_from_meta(meta)["stages"]:
            uid = stage_uid(stage)
            if uid not in seen:
                seen.add(uid)
                stages.append(dict(stage))
    return {"stages": stages, "train_flops": float(sum(s["flops"] for s in stages))}


def main():
    parser = argparse.ArgumentParser(description="uniform weight average of fine-tuned checkpoints of one base model")
    parser.add_argument("out_tag", help="name of the new checkpoint")
    parser.add_argument("tags", nargs="+", help="the ingredients: TAG (its last step), TAG:STEP or TAG:STEP+")
    parser.add_argument("--source", default="sft", choices=["sft", "rl"], help="where the ingredients and the soup live")
    parser.add_argument("--base", default=None,
                        help="[SOURCE:]TAG (source base by default) to print the ingredients' spread from")
    args = parser.parse_args()
    ingredients = [checkpoint for spec in args.tags for checkpoint in expand(args.source, spec)]
    if len(set(ingredients)) != len(ingredients):
        sys.exit("soup: an ingredient is listed twice")
    names = [f"{tag}:{step}" for tag, step in ingredients]
    out_dir = checkpoint_dir(args.source, args.out_tag)
    if os.path.exists(out_dir):
        sys.exit(f"soup: {args.out_tag} exists already, refusing to overwrite it")

    # Sum the ingredients' weights in float32, checking that they are the same model
    total, dtypes, latest = None, None, {}  # latest: run tag -> (step, meta) of its latest ingredient
    for (tag, step), name in zip(ingredients, names):
        state, meta = load(args.source, tag, step)
        if total is None:
            first_meta = meta
            shapes = {k: tuple(v.shape) for k, v in state.items()}
            dtypes = {k: v.dtype for k, v in state.items()}
            total = {k: v.float().clone() if v.is_floating_point() else v.clone() for k, v in state.items()}
        else:
            if {k: tuple(v.shape) for k, v in state.items()} != shapes:
                sys.exit(f"soup: {name} does not have the weights of {names[0]}")
            if meta.get("model_config") != first_meta.get("model_config"):
                sys.exit(f"soup: {name} does not have the model config of {names[0]}")
            for k, v in state.items():
                if v.is_floating_point():
                    total[k] += v.float()
                elif not torch.equal(v, total[k]):
                    sys.exit(f"soup: {name} differs from {names[0]} in the non-float tensor {k}")
        if tag not in latest or step > latest[tag][0]:
            latest[tag] = (step, meta)
        del state

    metas = [meta for _, meta in latest.values()]
    pretraining = [{stage_uid(s) for s in ledger_from_meta(m)["stages"] if s["stage"] == "base_train"} for m in metas]
    if not pretraining[0] or any(p != pretraining[0] for p in pretraining):
        sys.exit("soup: the ingredients do not come from one pretraining run (base model), so they cannot be averaged")

    n = len(ingredients)
    soup = {k: (v / n).to(dtypes[k]) if dtypes[k].is_floating_point else v for k, v in total.items()}
    out_step = max(step for _, step in ingredients)
    meta = dict(latest[ingredients[0][0]][1])
    meta["compute_ledger"] = merged_ledger(metas)
    meta["soup"] = {"ingredients": names, "source": args.source,
                    "method": "uniform average of the weights" if n > 1 else "copy of one checkpoint"}

    # Write it under a temporary name first, so that a failure leaves no half-written checkpoint behind
    tmp_dir = f"{out_dir}.tmp{os.getpid()}"
    os.makedirs(tmp_dir)
    torch.save(soup, os.path.join(tmp_dir, f"model_{out_step:06d}.pt"))
    with open(os.path.join(tmp_dir, f"meta_{out_step:06d}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.rename(tmp_dir, out_dir)

    terms = train_flops_by_term([meta])
    share = {t: 100 * f / TOTAL_BUDGET_FLOPS for t, f in terms.items()}
    what = f"uniform average of {n} checkpoints ({', '.join(names)})" if n > 1 else f"copy of {names[0]}"
    print(f"soup {args.out_tag}: {what}, ledger {sum(share.values()):.1f}% of B "
          f"(pretraining {share['pretrain']:.1f}%, SFT {share['sft']:.1f}%, RL {share['rl']:.1f}%)")

    if args.base and n > 1:  # how far apart are the ingredients, relative to their update from the reference?
        ref_source, _, ref_tag = args.base.rpartition(":")
        ref_source = ref_source or "base"
        reference, _ = load(ref_source, ref_tag, saved_steps(ref_source, ref_tag)[-1])
        keys = [k for k in total if dtypes[k].is_floating_point and k in reference and tuple(reference[k].shape) == shapes[k]]
        sq = lambda a, b: sum(float(((a(k) - b(k)) ** 2).sum()) for k in keys)
        mean = lambda k: total[k] / n
        update = sq(mean, lambda k: reference[k].float()) ** 0.5
        ratios = []
        for tag, step in ingredients:
            state, _ = load(args.source, tag, step)
            to_soup = sq(lambda k: state[k].float(), mean) ** 0.5
            to_ref = sq(lambda k: state[k].float(), lambda k: reference[k].float()) ** 0.5
            ratios.append(100 * to_soup / to_ref)
            del state
        print(f"soup {args.out_tag}: each ingredient is {min(ratios):.1f}-{max(ratios):.1f}% of its update from "
              f"{ref_source}:{ref_tag} away from the soup; the soup is {update:.4g} from it (L2 over {len(keys)} weight tensors)")


if __name__ == "__main__":
    main()
