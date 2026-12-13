#!/usr/bin/env python3
"""How much of the score difference between repeats of one recipe is real, and what is keeping the best repeat worth?

    python split_half.py GROUPS_FILE OUTPUTS_DIR

GROUPS_FILE has one "group tag tag ..." line per recipe (blank lines and # comments allowed): SFT checkpoints trained
the same way from the same base, which differ only through GPU numerics. OUTPUTS_DIR holds out-TAG.jsonl for each
tag, the per-problem records of scripts/evaluate.py --save-outputs. Missing tags are listed and skipped.

Method: the problems of each subset are cut at random into two halves, many times. Within a recipe, a repeat that is
truly better than its siblings is better on both halves; a repeat that was only lucky is not. So the covariance of the
repeats' deviations from their recipe mean on the two halves estimates the variance of true quality between repeats
(tau^2); the rest of the variance is problem-level luck (s^2 on the whole validation suite). From these: how well the
validation score ranks repeats, and the expected hidden-test gain of keeping the best of N repeats by validation score.
Also: how many problems flip between repeats, a check against the official results json, and each model's
per-problem correctness (hex) for later analysis.
"""
import glob
import json
import math
import os
import random
import sys

SPLITS = 200
HIDDEN = {"arithmetic": 400, "gsm8k_easy": 292, "python_math": 373, "mbpp_easy": 178}  # hidden suite sizes (README)
E_MAX = {2: 0.5642, 3: 0.8463, 4: 1.0294, 6: 1.2672, 8: 1.4236}  # expected maximum of N standard normal draws


def read_groups(path):
    groups = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].split()
            if len(line) >= 2:
                groups.append((line[0], line[1:]))
    return groups


def load(path):
    recs = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            recs[r["id"]] = (r["family"], r["subset"], bool(r["correct"]))
    return recs


def score(counts, sizes, keys):
    """Official score in %: subsets averaged within each family, families averaged (math and code weigh the same)."""
    fam = {}
    for k in keys:
        fam.setdefault(k[0], []).append(counts[k] / sizes[k])
    return 100 * sum(sum(v) / len(v) for v in fam.values()) / len(fam)


def official(tag):
    for path in sorted(glob.glob(os.path.join(os.environ.get("RESULTS_DIR", "results"), tag + ".json"))):
        try:
            with open(path) as f:
                return 100 * json.load(f)["summary"]["final_score"]
        except (OSError, ValueError, KeyError):
            continue
    return None


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    groups_file, outdir = sys.argv[1], sys.argv[2]
    groups, missing, models = [], [], {}
    for group, tags in read_groups(groups_file):
        present = []
        for tag in tags:
            path = os.path.join(outdir, f"out-{tag}.jsonl")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                models[tag] = load(path)
                present.append(tag)
            else:
                missing.append(tag)
        if present:
            groups.append((group, present))
    if not models:
        sys.exit("no model outputs found")

    ids = sorted(set.intersection(*(set(m) for m in models.values())))
    if any(len(m) != len(ids) for m in models.values()):
        print(f"warning: the models do not share the same problems; using the {len(ids)} they share")
    first = next(iter(models.values()))
    keys = sorted({first[i][:2] for i in ids})                      # (family, subset)
    by_key = {k: [i for i in ids if first[i][:2] == k] for k in keys}
    sizes = {k: len(v) for k, v in by_key.items()}
    bits = {t: {k: [int(m[i][2]) for i in by_key[k]] for k in keys} for t, m in models.items()}
    names = [k[1] for k in keys]

    print(f"{len(models)} models, {len(ids)} problems ({', '.join(f'{k[1]} {sizes[k]}' for k in keys)}), "
          f"{len(groups)} recipes; missing: {' '.join(missing) if missing else 'none'}")
    print()
    print(f"{'model':32s} {'recipe':16s} {'score':>6s} " + " ".join(f"{n[:7]:>7s}" for n in names) + "  official json")
    full = {}
    for group, tags in groups:
        for t in tags:
            counts = {k: sum(bits[t][k]) for k in keys}
            full[t] = score(counts, sizes, keys)
            off = official(t)
            check = "none found" if off is None else ("same" if abs(off - full[t]) < 0.005 else f"DIFFERS: {off:.2f}")
            print(f"{t:32s} {group:16s} {full[t]:6.2f} "
                  + " ".join(f"{100 * counts[k] / sizes[k]:7.2f}" for k in keys) + f"  {check}")

    reps = [(g, ts) for g, ts in groups if len(ts) >= 2]
    df = sum(len(ts) - 1 for _, ts in reps)
    print()
    if df < 2:
        print("not enough repeats for the split-half analysis")
        return

    # split halves: per recipe, sums over splits of the cross-products and squares of deviations from the recipe mean
    rng = random.Random(0)
    parts = ["score"] + names
    cross = {g: [0.0] * len(parts) for g, _ in reps}
    square = {g: [0.0] * len(parts) for g, _ in reps}
    for _ in range(SPLITS):
        half_a = {}
        for k in keys:
            order = list(range(sizes[k]))
            rng.shuffle(order)
            half_a[k] = order[: sizes[k] // 2]
        size_a = {k: len(half_a[k]) for k in keys}
        size_b = {k: sizes[k] - size_a[k] for k in keys}
        for g, ts in reps:
            va, vb = [], []
            for t in ts:
                ca = {k: sum(bits[t][k][i] for i in half_a[k]) for k in keys}
                cb = {k: sum(bits[t][k]) - ca[k] for k in keys}
                va.append([score(ca, size_a, keys)] + [100 * ca[k] / size_a[k] for k in keys])
                vb.append([score(cb, size_b, keys)] + [100 * cb[k] / size_b[k] for k in keys])
            for j in range(len(parts)):
                ma = sum(v[j] for v in va) / len(ts)
                mb = sum(v[j] for v in vb) / len(ts)
                for a, b in zip(va, vb):
                    cross[g][j] += (a[j] - ma) * (b[j] - mb) / SPLITS
                    square[g][j] += ((a[j] - ma) ** 2 + (b[j] - mb) ** 2) / 2 / SPLITS

    def estimate(j, leave_out=None):
        use = [(g, ts) for g, ts in reps if g != leave_out]
        d = sum(len(ts) - 1 for _, ts in use)
        tau2 = sum(cross[g][j] for g, _ in use) / d
        half_var = sum(square[g][j] for g, _ in use) / d
        return tau2, (half_var - tau2) / 2      # tau^2, and s^2 on the whole suite (a half has twice the variance)

    full_var = sum(sum((full[t] - sum(full[u] for u in ts) / len(ts)) ** 2 for t in ts) for _, ts in reps) / df
    print(f"Split-half analysis: {len(reps)} recipes with repeats, {df} degrees of freedom, {SPLITS} random splits.")
    print("tau = spread of TRUE quality between repeats of a recipe; s = problem-level luck on the validation suite.")
    print(f"{'':12s} {'tau^2':>7s} {'+-':>6s} {'z':>5s} {'tau':>6s} {'s':>6s} {'reliab.':>8s}"
          "   (points; +- is a jackknife over recipes; z = tau^2 / +-, real if above ~2)")
    results = {}
    for j, part in enumerate(parts):
        tau2, s2 = estimate(j)
        loo = [estimate(j, g)[0] for g, _ in reps]
        mean_loo = sum(loo) / len(loo)
        se = math.sqrt((len(loo) - 1) / len(loo) * sum((x - mean_loo) ** 2 for x in loo))
        results[part] = (tau2, s2, se)
        rel = max(tau2, 0) / (max(tau2, 0) + s2) if s2 > 0 else float("nan")
        z = tau2 / se if se > 0 else float("nan")
        print(f"{part:12s} {tau2:7.2f} {se:6.2f} {z:5.1f} {math.sqrt(max(tau2, 0)):6.2f} "
              f"{math.sqrt(max(s2, 0)):6.2f} {rel:8.2f}")
    tau2, s2, se = results["score"]
    s2_hidden = sum(results[k[1]][1] / len(keys) ** 2 * sizes[k] / HIDDEN.get(k[1], 2 * sizes[k]) for k in keys)
    print(f"check: spread of the full-suite scores within recipes {math.sqrt(full_var):.2f} "
          f"(expected sqrt(tau^2 + s^2) = {math.sqrt(max(tau2 + s2, 0)):.2f})")
    print()
    if tau2 <= 0:
        print("No detectable difference in true quality between repeats: their score differences are problem-level luck,")
        print("so keeping the best repeat by validation score gains nothing on the hidden test.")
    else:
        if tau2 < 2 * se:
            print(f"tau^2 is not clearly above zero (z = {tau2 / se:.1f}): the numbers below hold only if it is real.")
        r_vh = tau2 / math.sqrt((tau2 + s2) * (tau2 + s2_hidden))
        print(f"Validation-hidden correlation of repeats within a recipe: {r_vh:.2f}. "
              f"One model's hidden score varies by +-{math.sqrt(tau2 + s2_hidden):.2f} around its recipe's mean.")
        print("Expected hidden-test gain of keeping the best of N repeats by validation score: "
              + ", ".join(f"N={n} +{E_MAX[n] * tau2 / math.sqrt(tau2 + s2):.2f}" for n in sorted(E_MAX)))
    upper = max(tau2 + 1.645 * se, 0)
    print(f"Upper 95% bound on tau: {math.sqrt(upper):.2f}, so at most "
          f"+{E_MAX[4] * upper / math.sqrt(upper + max(s2, 1e-9)):.2f} for the best of 4 repeats.")

    print()
    print("Problems that flip between repeats (recipes with 3+ repeats), per subset:")
    big = [(g, ts) for g, ts in reps if len(ts) >= 3]
    for k in keys:
        always = never = mixed = 0
        union = inter = 0.0
        for g, ts in big:
            for i in range(sizes[k]):
                c = sum(bits[t][k][i] for t in ts)
                always += c == len(ts)
                never += c == 0
                mixed += 0 < c < len(ts)
        n = always + never + mixed
        if n:
            print(f"  {k[1]:12s} always right {100 * always / n:5.1f}%, always wrong {100 * never / n:5.1f}%, "
                  f"mixed {100 * mixed / n:5.1f}%")
    for g, ts in big:
        print(f"  {g}: solved by at least one of its {len(ts)} repeats "
              + ", ".join(f"{k[1]} {100 * sum(max(bits[t][k][i] for t in ts) for i in range(sizes[k])) / sizes[k]:.1f}%"
                          for k in keys))

    print()
    print("Mean number of problems on which two repeats of a recipe disagree:")
    for g, ts in reps:
        pairs = [(a, b) for x, a in enumerate(ts) for b in ts[x + 1:]]
        print(f"  {g:16s} " + ", ".join(
            f"{k[1]} {sum(sum(p != q for p, q in zip(bits[a][k], bits[b][k])) for a, b in pairs) / len(pairs):.1f}"
            for k in keys))

    print()
    print("Per-problem correctness, one row per model: each subset's problems sorted by id, 1 bit each, in hex "
          "(first problem = highest bit)")
    print("M-subsets " + " ".join(f"{k[1]}:{sizes[k]}" for k in keys))
    for group, tags in groups:
        for t in tags:
            row = []
            for k in keys:
                b = bits[t][k] + [0] * (-sizes[k] % 4)
                row.append("".join(f"{int(''.join(map(str, b[i:i + 4])), 2):x}" for i in range(0, len(b), 4)))
            print(f"M {t} {group} " + " ".join(row))


if __name__ == "__main__":
    main()
