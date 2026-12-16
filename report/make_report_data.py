"""
The report's tables, figures and in-text numbers, computed from files of this repository only: the official
evaluations and error analyses in results/, the job list results/jobs.tsv, and experiments/ (which run is which).

  python report/make_report_data.py          (from the repository root; needs matplotlib)

Writes report/tables/*.tex (the tables, and numbers.tex: one macro per number that the text quotes) and
report/figures/*.pdf, and prints every number with the runs it comes from (report/tables/numbers.txt).

Scores are in points (accuracy x 100). "sd" is the standard deviation over repeats; "se" the standard error of a mean
of paired differences. RL draws are counted as experiments/analysis/recipe_spread.py counts them: a finished run's last
checkpoint, copies of an average as draws of that average, and by default the first draw of each fine-tuning run.
"""
import ast
import glob
import json
import os
import re
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join("experiments", "analysis"))
import recipe_spread as rs  # noqa: E402

RES = "results"
TABLES = os.path.join("report", "tables")
FIGURES = os.path.join("report", "figures")
SUB = {"math/arithmetic": "arith", "math/gsm8k_easy": "gsm8k", "code/python_math": "pymath", "code/mbpp_easy": "mbpp"}
COLS = ["arith", "gsm8k", "pymath", "mbpp"]
NUM, LOG = {}, []

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "font.family": "serif"})


# ---------------------------------------------------------------- loading
STEMS = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(RES, "*.json")))


def load(stem):
    """One official evaluation: score, subsets, families (points) and the budget."""
    with open(os.path.join(RES, stem + ".json"), encoding="utf-8") as f:
        r = json.load(f)
    s = r["summary"]
    row = {"run": stem, "score": 100 * s["final_score"], "budget": r["budget"]}
    row.update({SUB[k]: 100 * v["accuracy"] for k, v in s["subsets"].items()})
    row.update({k: 100 * v for k, v in s["families"].items()})
    return row


def runs(pattern):
    """The evaluations whose name matches PATTERN (fine-tuned or base models; RL steps have their own names)."""
    rx = re.compile(pattern)
    return [load(s) for s in STEMS if rx.fullmatch(s)]


def mean_sd(xs):
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else None)


def se(xs):
    return st.stdev(xs) / len(xs) ** 0.5


def num(name, value, source, fmt="{:.2f}"):
    """A number quoted in the text: macro \\NAME in numbers.tex."""
    assert name.isalpha(), name     # a LaTeX macro name has letters only
    text = fmt.format(value) if not isinstance(value, str) else value
    if "+" in fmt:          # signed numbers: a real minus sign in the text
        text = f"${text}$"
    NUM[name] = text
    LOG.append(f"{name:24} {text:>12}   {source}")
    return value


def pm(m, s):
    return f"{m:.2f}" if s is None else f"{m:.2f} $\\pm$ {s:.2f}"


def write(name, text):
    with open(os.path.join(TABLES, name), "w", encoding="utf-8") as f:
        f.write(text)


# ---------------------------------------------------------------- RL draws (recipe_spread.py's rules)
TABLE = rs.jobs()
AVG = rs.averages(TABLE)
W1311 = {name: ing[1] for name, ing in AVG.items()
         if len(ing) == 2 and ing[0] == ing[1] + ":1311" and rs.G2P4.fullmatch(ing[1])}
PICK_AVG = rs.origin(rs.PICK.split("-", 1)[1].rsplit("-", 1)[0], AVG)
D12_RL_START = {"rl-pilot-1": "d12-mathcode", "rl-s2best-1": "study2-tgall-mmqa2-nosmol-r2",   # rl_run.sh START
                "rl-s2best-math": "study2-tgall-mmqa2-nosmol-r2", "rl-s3best-1": "study3-tg2-r1",
                "rl-d12x2-1": "d12-mathcode-2x"}
CODE_RUNS = {(job, start, tok) for job, cmd in TABLE.items()
             for start, tok in re.findall(r"([\w.-]+):(\de\d):\d+:\de\d", cmd)}   # rl_series START:MATH:EVERY:CODE


def code_rl(job, start, tok):
    return job in rs.CODE_RL_JOBS or (job, start, tok) in CODE_RUNS


def rl_last(job, start, tok):
    steps = sorted(glob.glob(os.path.join(RES, glob.escape(f"{job}-{start}-{tok}") + "-step*.json")))
    return load(os.path.basename(steps[-1])[:-5])


DRAWS = []   # (job, start, origin, tokens, code?, score) in the order the jobs ran
for job, start, tok, score in rs.finished_rl_runs(TABLE):
    DRAWS.append((job, start, rs.origin(start, AVG), tok, code_rl(job, start, tok), score))


def first_draws(select, tok="4e7", code=False):
    """{key: (first draw, all draws)} of the math-only (or code) RL runs with TOK tokens whose origin SELECT maps to a
    key (None = not counted)."""
    out = {}
    for job, start, o, t, c, score in DRAWS:
        k = select(o)
        if k is not None and t == tok and c == code:
            out.setdefault(k, []).append(score)
    return {k: (xs[0], xs) for k, xs in out.items()}


def main():
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)

    # ------------------------------------------------------------ the submitted model and the baseline
    pick = load(rs.PICK + "-step001134")
    base = load("d12_baseline")
    for key, row in (("pick", pick), ("base", base)):
        num(f"{key}Score", row["score"], row["run"])
        for c in COLS + ["math", "code"]:
            num(f"{key}{'Gsm' if c == 'gsm8k' else c.capitalize()}", row[c], row["run"])
    b = pick["budget"]
    B = b["budget_flops"]
    for key, flops in (("Pre", b["pretrain_flops"]), ("Sft", b["sft_flops"]), ("Rl", b["rl_flops"]),
                       ("Total", b["total_flops"])):
        num(f"share{key}", 100 * flops / B, pick["run"], "{:.1f}")
    num("baseShareTotal", 100 * base["budget"]["fraction_of_budget"], base["run"], "{:.1f}")
    fresh_run(pick)

    def sci(x):
        m, e = f"{x:.3e}".split("e")
        return f"${m} \\times 10^{{{int(e)}}}$"

    rows = [("$C_\\mathrm{pretrain}$: depth 14, 1.97\\,B tokens", b["pretrain_flops"]),
            ("$C_\\mathrm{SFT}$: \\G{}, 1,999 steps", b["sft_flops"]),
            ("$C_\\mathrm{RL}$: $6 \\times 10^7$ math, 0 code tokens", b["rl_flops"]),
            ("$C_\\mathrm{data}$ (declared): rule-based filters", b["data_flops"])]
    t = ["\\begin{tabular}{@{}lrr@{}}", "\\toprule", "Stage & FLOPs & Share of $B$ \\\\", "\\midrule"]
    t += [f"{name} & {sci(x) if x else '0'} & {100 * x / B:.1f}\\,\\% \\\\" for name, x in rows]
    t += ["\\midrule", f"\\textbf{{Total}} & {sci(b['total_flops'])} & \\textbf{{{100 * b['total_flops'] / B:.1f}\\,\\%}} \\\\"]

    # GPU use: every Slurm job (results/jobs.tsv), the studies and the from-scratch run; the hours count every job,
    # "ran" the jobs that ran and did not fail (two failed within a minute: they are not in experiments/README.md)
    hours, jobs, ran = 0.0, 0, 0
    with open(os.path.join(RES, "jobs.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            job, state, elapsed, gpus = line.rstrip("\n").split("\t")
            d, _, hms = elapsed.rpartition("-")
            h, m, s = map(int, hms.split(":"))
            dur = 24 * int(d or 0) + h + m / 60 + s / 3600
            hours += int(gpus) * dur
            jobs += 1
            ran += dur > 0 and state != "FAILED"
    assert ran == len(TABLE), (ran, len(TABLE))   # every job that ran has its row in experiments/README.md
    num("gpuHours", hours, "results/jobs.tsv", "{:.0f}")
    num("jobsRan", ran, "results/jobs.tsv", "{:d}")
    t += ["\\midrule", f"All jobs: {ran} on L40S GPUs & \\multicolumn{{2}}{{r}}{{{hours:.0f} GPU-hours}} \\\\",
          "\\bottomrule", "\\end{tabular}"]
    write("compute.tex", "\n".join(t) + "\n")

    t = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
         "Model & arith & gsm8k & pymath & mbpp & math & code & Score \\\\", "\\midrule"]
    for name, row in (("Starter (d12)", base), ("Ours (d14)", pick)):
        t.append(f"{name} & " + " & ".join(f"{row[c]:.1f}" for c in COLS + ["math", "code"])
                 + f" & \\textbf{{{row['score']:.2f}}} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    write("final.tex", "\n".join(t) + "\n")

    # ------------------------------------------------------------ the noise of one run
    groups = {}
    for stem in STEMS:        # repeats of a fine-tuning variant (not averages or their copies, not RL)
        if re.fullmatch(r".+-r\d+", stem) and "-step" not in stem and not stem.startswith("start-") \
                and stem not in AVG and not re.fullmatch(r".+-\de\d", stem):
            groups.setdefault(re.sub(r"-r\d+$", "", stem), []).append(load(stem)["score"])
    groups = {k: v for k, v in groups.items() if len(v) > 1}
    dof = sum(len(v) - 1 for v in groups.values())
    num("noiseSd", (sum((len(v) - 1) * st.variance(v) for v in groups.values()) / dof) ** 0.5,
        "pooled sd of repeats of a fine-tuning variant", "{:.1f}")
    num("noiseGroups", len(groups), "variants with repeats", "{:d}")
    num("noiseRuns", sum(len(v) for v in groups.values()), "their runs", "{:d}")

    # ------------------------------------------------------------ the recipe's RL draws
    recipe = first_draws(lambda o: W1311.get(o))
    plain = first_draws(lambda o: o if rs.G2P4.fullmatch(o) else None)
    coded = first_draws(lambda o: o if rs.G2P4.fullmatch(o) else None, code=True)
    first = [v[0] for v in recipe.values()]
    meanof = [st.mean(v[1]) for v in recipe.values()]
    m, s = mean_sd(first)
    num("recipeN", len(first), "recipe_spread.py", "{:d}")
    num("recipeDraws", sum(len(v[1]) for v in recipe.values()), "recipe_spread.py", "{:d}")
    num("recipeMean", m, "recipe_spread.py: first draws")
    num("recipeSd", s, "recipe_spread.py: first draws")
    num("recipeMin", min(first), "recipe_spread.py")
    num("recipeMax", max(first), "recipe_spread.py")
    m2, s2 = mean_sd(meanof)
    num("recipeMeanOfDraws", m2, "recipe_spread.py --draws mean")
    num("recipeSdOfDraws", s2, "recipe_spread.py --draws mean")

    pairs = sorted(r for r in plain if r in recipe)
    d_first = [recipe[r][0] - plain[r][0] for r in pairs]
    d_mean = [st.mean(recipe[r][1]) - st.mean(plain[r][1]) for r in pairs]
    num("avgN", len(pairs), "recipe_spread.py section 3", "{:d}")
    num("avgGain", st.mean(d_first), "recipe_spread.py section 3", "{:+.2f}")
    num("avgSe", se(d_first), "recipe_spread.py section 3")
    num("avgPos", sum(x > 0 for x in d_first), "recipe_spread.py section 3", "{:d}")
    num("avgGainMean", st.mean(d_mean), "recipe_spread.py section 3, --draws mean", "{:+.2f}")
    num("avgSeMean", se(d_mean), "recipe_spread.py section 3, --draws mean")

    # the submitted model's average: its RL draws
    pk = [(t_, sc) for job, start, o, t_, c, sc in DRAWS if o == PICK_AVG and not c]
    r4 = [sc for t_, sc in pk if t_ == "4e7"]
    r6 = [sc for t_, sc in pk if t_ == "6e7"]
    num("pickFirst", r4[0], "first RL draw of the chosen average (job mild2)")
    for key, xs in (("Four", r4[1:]), ("Six", r6)):
        m_, s_ = mean_sd(xs)
        num(f"rep{key}N", len(xs), "RL draws of the chosen average", "{:d}")
        num(f"rep{key}Mean", m_, "RL draws of the chosen average")
        num(f"rep{key}Sd", s_, "RL draws of the chosen average")
    num("repSixMax", max(r6), "RL draws of the chosen average at 6e7 (the submitted one)")
    # every finished RL run (both naming schemes): the submitted model is the best last checkpoint of them all
    lasts = []
    for path in glob.glob(os.path.join(RES, "errors-*.txt")):
        run = os.path.basename(path)[len("errors-"):-len(".txt")]
        steps = sorted(glob.glob(os.path.join(RES, glob.escape(run) + "-step*.json")))
        if steps:
            lasts.append(load(os.path.basename(steps[-1])[:-5])["score"])
    assert max(lasts) == pick["score"], "the submitted model is not the best last checkpoint"
    num("rlRuns", len(lasts), "finished RL runs (an error analysis and step results)", "{:d}")

    # RL after fine-tuning (plain, final step), paired with the fine-tuned start
    gains = [plain[r][0] - load(r)["score"] for r in pairs]
    num("rlGain", st.mean(gains), "plain RL 4e7 first draw minus its G2+P4 start", "{:+.2f}")
    num("rlGainSe", se(gains), "same")
    # code tokens in RL: 1e7 code + 4e7 math vs 4e7 math only, same start
    cpairs = sorted(r for r in coded if r in plain)
    d_code = [coded[r][0] - plain[r][0] for r in cpairs]

    # RL dose: first math-only draws of the same start with 2e7 and 4e7 tokens
    dose = {}
    for job, start, o, t_, c, sc in DRAWS:
        if not c:
            dose.setdefault(o, {}).setdefault(t_, sc)
    dpairs = sorted(o for o, d in dose.items() if "2e7" in d and "4e7" in d)
    d_dose = [dose[o]["4e7"] - dose[o]["2e7"] for o in dpairs]

    # ------------------------------------------------------------ controlled comparisons (fine-tuned models)
    D12C, D12X2 = r"d12-control-tg2b256-r\d+", r"d12x2-seeds-tg2b256-r\d+"
    D14 = r"d14-(mathcode|seeds|seeds2)-tg2b256-r\d+"
    sft_rows = [
        ("Pretraining data", "d12", "FineWeb", r"study12-tg2b256-r\d+", "+ FineMath, CodeParrot", D12C),
        ("Pretraining tokens", "d12", "1$\\times$", D12C, "2$\\times$", D12X2),
        ("Model size", "", "d12, 2$\\times$ tokens", D12X2, "d14", D14),
        ("", "", "d14", D14, "d16", r"d16-(mathcode|seeds)-tg2b256-r\d+"),
        ("", "", "d14", D14, "d18", r"d18-mathcode-tg2b256-r\d+"),
        ("Calculator loss mask", "d14", "none", r"abl1-none-r\d+", "mask", r"abl1-mask-r\d+"),
        ("Tool-call loss weight", "d14", "1", r"abl1-none-r\d+", "5", r"abl1-w5-r\d+"),
        ("GSM8K epochs", "d14", "1", r"dose1-gsm1-r\d+", "2", r"dose1-gsm2-r\d+"),
    ]
    t = ["\\begin{tabular}{@{}lllrrrrrrr@{}}", "\\toprule",
         "Decision & Control $\\rightarrow$ variant & \\% of $B$ & $n$ & Control & Variant & $\\Delta$arith & "
         "$\\Delta$gsm8k & $\\Delta$pymath & $\\Delta$mbpp \\\\", "\\midrule",
         "\\multicolumn{10}{@{}l}{\\emph{Fine-tuned models (the same fine-tuning on each base, or the same base)}} "
         "\\\\"]
    for i, (dec, base_, cl, cp, vl, vp) in enumerate(sft_rows):
        c_, v_ = runs(cp), runs(vp)
        assert c_ and v_, (cp, vp)
        mc, sc = mean_sd([x["score"] for x in c_])
        mv, sv = mean_sd([x["score"] for x in v_])
        shares = [f"{100 * rr[0]['budget']['fraction_of_budget']:.0f}" for rr in (c_, v_)]
        share = "" if not dec.startswith(("Pre", "Model")) and dec else \
            (shares[0] if shares[0] == shares[1] else f"{shares[0]} $\\rightarrow$ {shares[1]}")
        deltas = " & ".join(f"${st.mean(x[c] for x in v_) - st.mean(x[c] for x in c_):+.1f}$" for c in COLS)
        t.append(f"{dec} & {cl} $\\rightarrow$ {vl} & {share} & {len(c_)}/{len(v_)} & {pm(mc, sc)} & "
                 f"{pm(mv, sv)} & {deltas} \\\\")
        LOG.append(f"ablation {dec or '(size)'}: {cl} {pm(mc, sc)} (n {len(c_)}) -> {vl} {pm(mv, sv)} (n {len(v_)})")
        key = ["Mix", "Tok", "SizeA", "SizeB", "SizeC", "Mask", "Weight", "Gsm"][i]
        num(f"abl{key}C", mc, cp)
        num(f"abl{key}V", mv, vp)
        num(f"abl{key}D", mv - mc, f"{vp} minus {cp}", "{:+.2f}")

    def paired_cols(a_rows, b_rows):
        return " & ".join(f"${st.mean(b[c] - a[c] for a, b in zip(a_rows, b_rows)):+.1f}$" for c in COLS)

    t += ["\\midrule", "\\multicolumn{10}{@{}l}{\\emph{RL ($4 \\times 10^7$ math tokens unless noted), "
          "paired by G2+P4 fine-tuning run, first RL draws}} \\\\"]

    # SFT start -> RL
    starts = [load(r) for r in pairs]
    ends = [rl_last(*_first_run(r, "plain")) for r in pairs]
    t.append(f"RL after fine-tuning & final step $\\rightarrow$ + RL & & {len(pairs)} & "
             f"{pm(*mean_sd([x['score'] for x in starts]))} & {pm(*mean_sd([x['score'] for x in ends]))} & "
             f"{paired_cols(starts, ends)} \\\\")
    # plain -> W1311
    w_rows = [rl_last(*_first_run(r, "w1311")) for r in pairs]
    t.append(f"Checkpoint average & final step $\\rightarrow$ W1311 & & {len(pairs)} & "
             f"{pm(*mean_sd([x['score'] for x in ends]))} & {pm(*mean_sd([x['score'] for x in w_rows]))} & "
             f"{paired_cols(ends, w_rows)} \\\\")
    # code tokens
    c_rows = [rl_last(*_first_run(r, "code")) for r in cpairs]
    p_rows = [rl_last(*_first_run(r, "plain")) for r in cpairs]
    t.append(f"Code tokens in RL & 0 $\\rightarrow$ $10^7$ & & {len(cpairs)} & "
             f"{pm(*mean_sd([x['score'] for x in p_rows]))} & {pm(*mean_sd([x['score'] for x in c_rows]))} & "
             f"{paired_cols(p_rows, c_rows)} \\\\")
    num("codeRlN", len(cpairs), "crl1 vs plain RL, same start", "{:d}")
    num("codeRlDiff", st.mean(d_code), "crl1 vs plain RL, same start", "{:+.2f}")
    num("codeRlArith", st.mean(b["arith"] - a["arith"] for a, b in zip(p_rows, c_rows)), "same", "{:+.1f}")
    t.append(f"RL tokens & $4 \\rightarrow 6 \\times 10^7$, chosen average & & {len(r4) - 1}/{len(r6)} & "
             f"{pm(*mean_sd(r4[1:]))} & {pm(*mean_sd(r6))} & & & & \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    write("ablations.tex", "\n".join(t) + "\n")
    LOG.append(f"RL dose 2e7 -> 4e7, paired by start ({len(dpairs)}): {st.mean(d_dose):+.2f} (se {se(d_dose):.2f}), "
               f"positive in {sum(x > 0 for x in d_dose)}: {dpairs}")
    num("doseN", len(dpairs), "math-only RL from the same start with 2e7 and 4e7 tokens", "{:d}")
    num("doseDiff", st.mean(d_dose), "same", "{:+.2f}")
    num("doseSe", se(d_dose), "same")
    num("dosePos", sum(x > 0 for x in d_dose), "same", "{:d}")
    num("rlGainN", len(pairs), "plain RL 4e7 first draws paired with their G2+P4 start", "{:d}")

    # ------------------------------------------------------------ figures
    figure_progression(starts, ends, w_rows)
    figure_averaging(pairs, plain, recipe)
    figure_spread(first, r4, r6, pick["score"])
    data_table()
    error_numbers()
    negatives(plain, recipe)
    jobs_table()

    with open(os.path.join(TABLES, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write("% Generated by report/make_report_data.py from results/; do not edit.\n")
        for k, v in NUM.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    with open(os.path.join(TABLES, "numbers.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print("\n".join(LOG))


def _first_run(run, kind):
    """(job, start, tokens) of the first RL draw of fine-tuning run RUN: plain (from its final step), w1311 (from its
    W1311 average) or code (plain, with code tokens)."""
    for job, start, o, t, c, score in DRAWS:
        if t != "4e7" or c != (kind == "code"):
            continue
        if (kind in ("plain", "code") and o == run) or (kind == "w1311" and W1311.get(o) == run):
            return job, start, t
    raise KeyError((run, kind))


def figure_progression(starts, ends, w_rows):
    """Score by stage of the recipe: mean and sd over repeats (n under each point). The last three stages are the same
    fine-tuning runs (those with both RL runs), so their differences are paired."""
    stages = [
        ("Starter baseline (d12)", [x["score"] for x in runs(r"d12_baseline|sft-rerun-2")]),
        ("Math+code pretraining", [x["score"] for x in runs(r"d12-mathcode")]),
        ("Our fine-tuning data (d12)", [x["score"] for x in runs(r"d12-control-tg2b256-r\d+")]),
        ("Depth 14", [x["score"] for x in runs(r"d14-(mathcode|seeds|seeds2)-tg2b256-r\d+")]),
        ("Calculator loss masks", [x["score"] for x in runs(r"calc2-m2open-r\d+")]),
        ("G2+P4 data, all runs", [x["score"] for x in runs(r"(code7|code8|cand10|cand13|cand15)-gp4-r\d+")]),
        ("G2+P4, runs with both RL", [x["score"] for x in starts]),
        ("+ RL from the final step", [x["score"] for x in ends]),
        ("+ RL from the W1311 average", [x["score"] for x in w_rows]),
    ]
    means = {}
    for (label, xs), key in zip(stages, ["Base", "Mix", "Ft", "Deep", "Mask", "Gp", "Paired", "Rl", "Avg"]):
        m, s = mean_sd(xs)
        means[key] = m
        LOG.append(f"progression {label.replace(chr(10), ' '):24} n {len(xs):2}  {pm(m, s)}")
        num(f"prog{key}", m, f"progression: {label.replace(chr(10), ' ')}")
        num(f"prog{key}N", len(xs), "same", "{:d}")
        if s is not None:
            num(f"prog{key}Sd", s, "same")
    num("progFtGain", means["Ft"] - means["Mix"], "progression: fine-tuning data minus mixture",
        "{:.1f}")
    starts = [load("start-" + D12_RL_START[r])["score"] for r in ("rl-s2best-1", "rl-s2best-math", "rl-s3best-1",
                                                                  "rl-d12x2-1")]
    ends = [load(sorted(x for x in STEMS if x.startswith(r + "-step"))[-1])["score"]
            for r in ("rl-s2best-1", "rl-s2best-math", "rl-s3best-1", "rl-d12x2-1")]
    num("dRlN", len(ends), "depth-12 RL from strong fine-tuned models", "{:d}")
    num("dRlStart", st.mean(starts), "same: start models")
    num("dRlEnd", st.mean(ends), "same: last checkpoints")
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    k = len(stages)
    for i, (label, v) in enumerate(stages):
        y = k - 1 - i
        m, s = mean_sd(v)
        ax.scatter(v, [y] * len(v), s=5, color="0.6", zorder=1, lw=0)
        ax.errorbar(m, y, xerr=s or 0, fmt="o", color="black", ms=3.2, capsize=2, lw=0.8, zorder=2)
        ax.annotate(f"{m:.1f} ({len(v)})", (63, y), ha="left", va="center", fontsize=6, annotation_clip=False)
    ax.axvline(NUM_F("pickScore"), color="black", lw=0.6, ls="--")
    ax.set_yticks(range(k))
    ax.set_yticklabels([s_[0] for s_ in stages][::-1], fontsize=6.5)
    ax.set_xlabel("Validation score (number of runs)", fontsize=6.5)
    ax.set_xlim(0, 62)
    ax.grid(axis="x", lw=0.3, color="0.85")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIGURES, "progression.pdf"), metadata={"CreationDate": None})  # no date: the same bytes on every run
    plt.close(fig)


def figure_averaging(pairs, plain, recipe):
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    for i, r in enumerate(sorted(pairs, key=lambda r: plain[r][0])):
        a, b = plain[r][0], recipe[r][0]
        ax.plot([i, i], [a, b], color="0.6", lw=0.8)
        ax.scatter([i], [a], marker="o", facecolor="white", edgecolor="black", s=14, lw=0.7, zorder=3,
                   label="final step + RL" if i == 0 else None)
        ax.scatter([i], [b], marker="s", color="black", s=12, zorder=3, label="W1311 average + RL" if i == 0 else None)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([str(i + 1) for i in range(len(pairs))])
    ax.set_xlabel("G2+P4 fine-tuning run (sorted by the plain RL score)")
    ax.set_ylabel("Validation score")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", lw=0.3, color="0.85")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIGURES, "averaging.pdf"), metadata={"CreationDate": None})  # no date: the same bytes on every run
    plt.close(fig)


def figure_spread(first, r4, r6, picked):
    groups = [("Recipe: one\nrun each", first), ("Chosen average,\nRL $4\\times10^7$", r4[1:]),
              ("Chosen average,\nRL $6\\times10^7$", r6)]
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    for i, (label, v) in enumerate(groups):
        jitter = [(k % 5 - 2) * 0.06 for k in range(len(v))]
        ax.scatter([i + j for j in jitter], v, s=10, facecolor="white", edgecolor="black", lw=0.6, zorder=3)
        m, s = mean_sd(v)
        ax.errorbar(i + 0.3, m, yerr=s, fmt="s", color="black", ms=3, capsize=2, lw=0.8)
    ax.scatter([2], [picked], marker="*", s=60, color="black", zorder=4, label="submitted")
    ax.scatter([1], [r4[0]], marker="x", s=18, color="black", zorder=4, label="first draw of the chosen average")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylabel("Validation score")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", lw=0.3, color="0.85")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIGURES, "spread.pdf"), metadata={"CreationDate": None})  # no date: the same bytes on every run
    plt.close(fig)


def data_table():
    """The submitted model's data: the packaged data manifest, the pretraining mixture and the runner's fine-tuning
    mixture (weights are epochs)."""
    with open(os.path.join(RES, "submission_data_manifest.json"), encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    with open(os.path.join("configs", "mixtures", "example_math_code.json"), encoding="utf-8") as f:
        weights = json.load(f)["sources"]
    with open(os.path.join("runs", "experiment.sh"), encoding="utf-8") as f:
        epochs = dict(x.split(":") for x in re.search(r"--mixture=([\w:,]+)", f.read().split("chat_sft")[1]).group(1)
                      .split(","))
    t = ["\\begin{tabular}{@{}llrrl@{}}", "\\toprule",
         "Source & Use & Documents & Removed & Selection \\\\", "\\midrule"]
    order = {"pretrain": 0, "sft": 1, "rl": 2}
    removed = 0
    for src in sorted(sources, key=lambda x: order[x["kind"]]):
        name, kind, c = src["name"], src["kind"], src["counts"]
        use = {"pretrain": f"pretraining, weight {weights.get(name, 0):g}",
               "sft": f"fine-tuning, {epochs.get(name, '?')} epochs",
               "rl": "RL (fixed problems)"}[kind]
        flt = src["spec"].get("filter", "")
        sel = f"\\texttt{{{flt.split(':')[1].replace('_', chr(92) + '_')}}}" if flt else "--"
        if kind == "sft" and name not in epochs:
            continue
        removed += c["contaminated"]
        if kind == "sft":
            num("docs" + "".join(ch for ch in name.title() if ch.isalpha()), c["train"], "data manifest", "{:,d}")
        t.append(f"\\texttt{{{name.replace('_', chr(92) + '_')}}} & {use} & {c['train']:,} & {c['contaminated']} & "
                 f"{sel} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    write("data.tex", "\n".join(t) + "\n")
    num("decontRemoved", removed, "results/submission_data_manifest.json", "{:d}")


def error_summary(run):
    """Per subset of results/errors-RUN.txt: correct, outcomes {label: count}, calculator use."""
    out, cur = {}, None
    with open(os.path.join(RES, f"errors-{run}.txt"), encoding="utf-8") as f:
        for line in f:
            m = re.match(r"(\w+/\w+) \((\d+) problems\): correct (\d+)", line)
            if m:
                cur = out[SUB[m.group(1)]] = {"n": int(m.group(2)), "correct": int(m.group(3)), "outcomes": {}}
            elif cur is not None and line.strip().startswith("outcomes:"):
                for part in line.split("outcomes:", 1)[1].split("·"):
                    label, _, count = part.strip().rpartition(" ")
                    cur["outcomes"][label] = int(count)
            elif cur is not None and line.strip().startswith("calculator:"):
                m = re.search(r"used in (\d+) of (\d+).*in (\d+) wrong answers", line)
                cur["calc"], cur["calc_right"] = int(m.group(1)), int(m.group(3))
            elif line.startswith("examples"):
                break
    return out


def error_numbers():
    e = error_summary(rs.PICK)
    o = lambda sub, label: e[sub]["outcomes"].get(label, 0)
    src = f"results/errors-{rs.PICK}.txt"
    num("errArithCalc", e["arith"]["calc"], src, "{:d}")
    num("errArithCalcRight", e["arith"]["calc_right"], src, "{:d}")
    num("errArithWrong", o("arith", "wrong answer after '####'"), src, "{:d}")
    num("errArithCut", o("arith", "cut off before '####'"), src, "{:d}")
    num("errGsmCalc", e["gsm8k"]["calc"], src, "{:d}")
    num("errGsmWrong", o("gsm8k", "wrong answer after '####'"), src, "{:d}")
    num("errPyFail", o("pymath", "a test failed (wrong result)"), src, "{:d}")
    num("errPySyntax", o("pymath", "syntax error"), src, "{:d}")
    num("errMbppFail", o("mbpp", "a test failed (wrong result)"), src, "{:d}")
    num("errMbppSyntax", o("mbpp", "syntax error"), src, "{:d}")
    num("errMbppExc", sum(v for k, v in e["mbpp"]["outcomes"].items() if k.startswith("exception")), src, "{:d}")
    num("errMbppCut", o("mbpp", "cut off at 512 tokens"), src, "{:d}")
    num("errMbppNoDef", sum(v for k, v in e["mbpp"]["outcomes"].items() if k.startswith("no ")), src, "{:d}")
    for key, pat in (("None", r"abl1-none-r\d+"), ("Mask", r"abl1-mask-r\d+")):
        names = [s for s in STEMS if re.fullmatch(pat, s)]
        es = [error_summary(n) for n in names]
        num(f"calcArith{key}", st.mean(x["arith"]["calc"] for x in es), f"errors of {pat}", "{:.0f}")
        num(f"calcGsm{key}", st.mean(x["gsm8k"]["calc"] for x in es), f"errors of {pat}", "{:.0f}")


def rl_first_by(pattern, tok="4e7"):
    """{origin: first math-only RL draw} for the RL starts whose origin matches PATTERN."""
    out = {}
    for job, start, o, t, c, score in DRAWS:
        if not c and t == tok and re.fullmatch(pattern, o):
            out.setdefault(o, score)
    return out


def negatives(plain, recipe):
    """Ideas that did not make it into the recipe, each against the matching G2+P4 runs (pooled, same base) or paired
    with the same fine-tuning runs."""
    pool_sft = [x["score"] for x in runs(r"(code7|code8|cand10|cand13|cand15)-gp4-r\d+")]
    pool_rl = [v[0] for v in plain.values()]
    rows = []

    def add(key, idea, ctrl_label, c, v, paired=False):
        mc, sc = mean_sd(c)
        mv, sv = mean_sd(v)
        if paired:
            d = [b - a for a, b in zip(c, v)]
            diff = f"${st.mean(d):+.2f}$ (se {se(d):.2f})" if len(d) > 1 else f"${d[0]:+.2f}$"
            num(f"neg{key}", st.mean(d), idea, "{:+.2f}")
        else:
            diff = f"${mv - mc:+.2f}$"
            num(f"neg{key}", mv - mc, idea, "{:+.2f}")
        rows.append(f"{idea} & {ctrl_label} & {len(c)}/{len(v)} & {pm(mc, sc)} & {pm(mv, sv)} & {diff} \\\\")

    for key, idea, pat in (("Neg", "Negative-answer problems (MetaMathQA, 20 or 60 epochs)", r"neg2-gpn(20|60)-r\d+"),
                           ("Psix", "Python functions 6 epochs instead of 4 (P6)", r"code9-gp6-r\d+"),
                           ("Gfour", "GSM8K 4 epochs instead of 2 (G4+P4)", r"combo4-p4-r\d+")):
        sft = [x["score"] for x in runs(pat)]
        add(key + "Sft", idea + ", fine-tuned", "G2+P4 (all runs)", pool_sft, sft)
        rl = list(rl_first_by(pat).values())
        if rl:
            add(key + "Rl", idea + ", + RL", "G2+P4 + RL (plain)", pool_rl, rl)
    stop = [x["score"] for x in runs(r"stop1-stop[38]-r\d+")]
    add("Stop", "Loss weight 3 or 8 on the final-answer marker", "the same data, mask only",
        [x["score"] for x in runs(r"abl1-mask-r\d+")], stop)
    late = rl_first_by(r"late1-s1748-r\d+")
    runs_ = [AVG[k][0].split(":")[0] for k in late]
    add("Late", "RL from fine-tuning step 1748 instead of the final step", "the same runs, final step",
        [plain[r][0] for r in runs_], list(late.values()), paired=True)
    for key, pat, label in (("Tthree", r"soup3-t3-r\d+", "Average of steps 1311, 1748, final (W1311 + 1748)"),
                            ("Tfour", r"soup3-t4-r\d+", "Average of steps 874 to final")):
        got = rl_first_by(pat)
        runs_ = [AVG[k][0].split(":")[0] for k in got]
        add(key, label, "the same runs, W1311", [recipe[r][0] for r in runs_], list(got.values()), paired=True)
    t = ["\\begin{tabular}{@{}p{5.6cm}p{3.2cm}rrrr@{}}", "\\toprule",
         "Idea & Compared with & $n$ & Control & Variant & Difference \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabular}"]
    write("negatives.tex", "\n".join(t) + "\n")
    LOG.extend(r.replace("$\\pm$", "+-") for r in rows)


def fresh_run(pick):
    """The from-scratch run of runs/experiment.sh (job fresh1): its scores, its ledger and data fingerprints against the
    submitted model's (results/fresh-test-fresh1.txt, results/submission_data_manifest.json), and its stage times
    (results/fresh1-log.txt)."""
    fresh = load("fresh1-rl_final")
    num("freshScore", fresh["score"], fresh["run"])
    num("freshSft", load("fresh1-sft_g2p4")["score"], "fresh1-sft_g2p4: its fine-tuned model")
    num("freshAvg", load("fresh1-sft_g2p4_avg")["score"], "fresh1-sft_g2p4_avg: its W1311 average")
    num("pickPackage", load("fresh1-pick-package")["score"],
        "fresh1-pick-package: the submitted model, packaged, on 1 GPU as the graders run it")
    fb, pb = fresh["budget"], pick["budget"]
    assert fb["pretrain_flops"] == pb["pretrain_flops"] and fb["sft_flops"] == pb["sft_flops"], "ledgers differ"
    num("freshShareTotal", 100 * fb["fraction_of_budget"], fresh["run"], "{:.2f}")
    num("pickShareTotalTwo", 100 * pb["fraction_of_budget"], pick["run"], "{:.2f}")
    with open(os.path.join(RES, "fresh-test-fresh1.txt"), encoding="utf-8") as f:
        facts = f.read()
    steps = {m.group(1): int(m.group(2)) for m in re.finditer(r"^ +(\w+) [0-9.e+]+ FLOPs .*?'step': (\d+)", facts, re.M)}
    num("freshRlSteps", steps["rl"], "fresh-test-fresh1.txt: RL steps to 6e7 math tokens", "{:,d}")
    num("pickRlSteps", int(re.search(r"-step(\d+)$", pick["run"]).group(1)), pick["run"], "{:,d}")
    rollout = float(re.search(r"^ +rl [0-9.e+]+ FLOPs .*?'rollout_flops': ([0-9.e+]+)", facts, re.M).group(1))
    num("freshRollout", rollout / 1e16, "fresh-test-fresh1.txt: rollout FLOPs of its RL, in 1e16", "{:.1f}")
    num("freshRolloutShare", 100 * rollout / fb["budget_flops"], "fresh-test-fresh1.txt: rollout FLOPs, % of B", "{:.1f}")
    # scripts/check_flops.py on CPU (results/check_flops.txt): the prefill line at three settings
    with open(os.path.join(RES, "check_flops.txt"), encoding="utf-8") as f:
        checks = {m.group(1).strip(): float(m.group(2)) for m in re.finditer(
            r"^\$ python -m scripts\.check_flops (.*)\n(?:.*\n)*?prefill +\S+ +\S+ +(-?[0-9.]+)%", f.read(), re.M)}
    for key, args in (("Default", "--depth 14"), ("Long", "--depth 14 --max-seq-len 1024"),
                      ("Base", "--depth 12 --max-seq-len 1024")):
        num(f"checkPrefill{key}", abs(checks[args]), f"check_flops.txt, {args}: prefill estimate below measured, %",
            "{:.1f}")
    prints = {}
    for m in re.finditer(r"^ +data (\{.*\})$", facts, re.M):
        for kind, fps in ast.literal_eval(m.group(1)).items():
            prints.update({(kind, name): fp for name, fp in fps.items()})
    with open(os.path.join(RES, "submission_data_manifest.json"), encoding="utf-8") as f:
        manifest = {(s["kind"], s["name"]): s["fingerprint"] for s in json.load(f)["sources"]}
    assert set(prints) == set(manifest), (sorted(prints), sorted(manifest))
    same = [k for k, fp in prints.items() if manifest[k].startswith(fp)]
    assert len(same) == len(manifest), "a data fingerprint differs"
    num("freshPrints", len(same), "data fingerprints of fresh1's ledger equal to the submitted model's (16 hex digits)",
        "{:d}")
    # stage times: every command of the runner with its start time (bash -x)
    with open(os.path.join(RES, "fresh1-log.txt"), encoding="utf-8") as f:
        log = f.read()
    marks = [(m.group(1), m.group(2)) for m in re.finditer(r"^(\d\d:\d\d:\d\d) \+ (?:torchrun .*?-m |python -m )"
                                                          r"scripts\.(\w+)", log, re.M)]
    end = re.search(r"^(\d\d:\d\d:\d\d) == runner: exit code 0 after (\d+) min", log, re.M)
    sec = lambda t: (lambda h, m, s_: 3600 * h + 60 * m + s_)(*map(int, t.split(":")))
    times = [sec(t) for t, _ in marks] + [sec(end.group(1))]
    minutes = {}
    for (t, script), t0, t1 in zip(marks, times, times[1:]):
        minutes[script] = minutes.get(script, 0) + (t1 - t0) / 60
    num("freshMinutes", int(end.group(2)), "fresh1-log.txt: the runner, end to end", "{:d}")
    num("pickEvalSeconds", int(re.search(r"== package evaluated like the graders do \(1 GPU, batch 256\) in (\d+) s", log)
                               .group(1)), "fresh1-log.txt: the package evaluated as the graders run it", "{:d}")
    num("freshMinData", minutes["prepare_data"], "fresh1-log.txt: both data commands", "{:.0f}")
    num("freshMinPre", minutes["base_train"], "fresh1-log.txt: pretraining", "{:.0f}")
    num("freshMinSft", minutes["chat_sft"], "fresh1-log.txt: fine-tuning", "{:.0f}")
    num("freshMinRl", minutes["chat_rl"], "fresh1-log.txt: RL", "{:.0f}")
    LOG.append("fresh1 stage minutes: " + ", ".join(f"{k} {v:.1f}" for k, v in minutes.items()))


def jobs_table():
    """Every job of experiments/README.md, in its order: GPU-hours, the fine-tuned or base models it evaluated (by
    variant: mean, sd, n) and its RL runs (by start and tokens: mean, sd, n of the last checkpoints)."""
    hours = {}
    with open(os.path.join(RES, "jobs.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            job, state, elapsed, gpus = line.rstrip("\n").split("\t")
            d, _, hms = elapsed.rpartition("-")
            h, m, s = map(int, hms.split(":"))
            hours[job] = int(gpus) * (24 * int(d or 0) + h + m / 60 + s / 3600)
    names = sorted(TABLE, key=len, reverse=True)
    owner = {"d12_baseline": "baseline-d12"}
    models = {}
    for stem in STEMS:
        if "-step" in stem or stem.startswith("start-") or stem == "submission_data_manifest" \
                or stem in ("fresh1-pick-package", "fresh1-rl_final"):
            continue
        job = owner.get(stem) or next((j for j in names if stem == j or stem.startswith(j + "-")), None)
        if job:
            variant = re.sub(r"-r\d+$", "", stem[len(job) + 1:] if stem.startswith(job + "-") else stem) or job
            models.setdefault(job, {}).setdefault(variant, []).append(load(stem)["score"])
    rl = {}
    for job, start, o, t, c, score in DRAWS:
        key = (re.sub(r"-r\d+$", "", start), t + (" + code" if c else ""))
        rl.setdefault(job, {}).setdefault(key, []).append(score)
    for path in sorted(glob.glob(os.path.join(RES, "errors-*.txt"))):   # RL runs named after their job (rl_run.sh)
        run = os.path.basename(path)[len("errors-"):-len(".txt")]
        steps = sorted(glob.glob(os.path.join(RES, glob.escape(run) + "-step*.json")))
        job = next((j for j in names if run == j or run.startswith(j + "-")), None)
        if steps and job and not re.fullmatch(r"[a-z0-9]+-.+-\de\d", run):
            end = load(os.path.basename(steps[-1])[:-5])["score"]
            start = D12_RL_START.get(run)
            label = f"from {start} ({load('start-' + start)['score']:.1f})" if start else run
            rl.setdefault(job, {}).setdefault((label, "RL"), []).append(end)
    rl.setdefault("fresh1", {})[("sft_g2p4_avg", "6e7")] = [load("fresh1-rl_final")["score"]]   # the runner's RL
    esc = lambda x: x.replace("_", "\\_")
    fmt = lambda xs: f"{st.mean(xs):.1f}" + (f"$\\pm${st.stdev(xs):.1f}" if len(xs) > 1 else "") + f" ({len(xs)})"
    head = ("Job & GPU-h & Fine-tuned or base models: variant, mean$\\pm$sd ($n$) & RL: start, tokens, "
            "mean$\\pm$sd ($n$) \\\\")
    t = ["\\begin{longtable}{@{}lrp{7.0cm}p{5.6cm}@{}}",
         "\\caption{Every job, in the order of \\texttt{experiments/README.md}. GPU-hours: elapsed time $\\times$ 4 "
         "GPUs (results/jobs.tsv). RL: the last checkpoint of each finished run.}\\label{tab:jobs} \\\\",
         "\\toprule", head, "\\midrule", "\\endfirsthead", "\\toprule", head, "\\midrule", "\\endhead"]
    section = None
    with open("experiments/README.md", encoding="utf-8") as f:
        for line in f:
            if line.startswith("### "):
                section = line[4:].strip()
                t.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{esc(section)}}}}} \\\\")
                continue
            m = re.match(r"\| ([a-z0-9-]+) \| [0-9a-f]{7} \|", line)
            if not m:
                continue
            job = m.group(1)
            ms_ = "; ".join(f"{esc(v)} {fmt(xs)}" for v, xs in sorted(models.get(job, {}).items(),
                                                                         key=lambda kv: -st.mean(kv[1])))
            rs_ = "; ".join(f"{esc(s)} {tok} {fmt(xs)}" for (s, tok), xs in rl.get(job, {}).items())
            gh = f"{hours[job]:.0f}" if job in hours else "--"
            t.append(f"{esc(job)} & {gh} & {ms_ or '--'} & {rs_ or '--'} \\\\")
    t += ["\\bottomrule", "\\end{longtable}"]
    write("jobs.tex", "\n".join(t) + "\n")


def NUM_F(name):
    return float(NUM[name])


if __name__ == "__main__":
    main()
