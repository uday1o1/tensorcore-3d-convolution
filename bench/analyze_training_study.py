"""Does placing large kernels deep buy accuracy, and at what cost?

Reads the per-case validation summaries in results/validation/ and analyses the
trained placement study: MedNeXt-B on MSD Liver, fold 0, 150 epochs, the same
plans and the same evaluation path for every run.

DESIGN. The comparison is repeated over independent chains. Each chain has its
own kernel 3 base (seeds 1, 3 and 4), and from that base's final checkpoint:
  continued   kernel 3 trained again by the UpKern protocol with nothing
              enlarged, the control for UpKern's extra training
  3-5-5-7     large kernels in the deep stages, UpKern initialized
  5-5-5-5     uniform enlargement (MedNeXt's kernel 5), UpKern initialized
Chain 1 also has single runs of 3-3-5-5 and of 3-5-5-7 trained from scratch,
and the study has one nnU-Net run, filed under chain 1 in RUNS below. Within a chain every contrast is paired on the same starting weights;
the spread of a contrast across chains is how much it varies between
independent trainings, and the tests below use only that spread.

STATISTICS (fixed before the replicate chains were trained). The primary
endpoint is liver Dice, the mean over the 27 validation cases. n is the number
of chains in which both runs of a contrast completed.
  Family A   does P in {3-5-5-7, 5-5-5-5} improve on continued kernel 3?
             d_c = Dice(P) - Dice(continued) in chain c. One-sided one-sample
             t-test of mean d <= 0, Holm over the two placements at 0.05
             (family size fixed at 2; a contrast with n = 1 is not tested and
             enters Holm with p = 1). Reported with the minimum resolvable
             effect and an exclusion check: the one-sided 95% upper bound of
             mean d against the target effect, 0.002: MedNeXt's reported gains
             for uniform kernel 5 over kernel 3 on BTCV and AMOS22 (0.0022 and
             0.0024), averaged and rounded down (analyze_variance_pilot.py).
  Family B   is Q in {3-5-5-7, continued kernel 3} within 0.001 liver Dice
             of 5-5-5-5? e_c = Dice(Q) - Dice(5-5-5-5). One-sided t-test of
             mean e <= -0.001, Holm over the two at 0.05. Continued kernel 3
             is tested alongside 3-5-5-7 as a check: the retention wording for
             3-5-5-7 requires that kernel 3 fails, so the test cannot favour
             the deep placement by construction.
  Positive   the kernel 3 bases against the single nnU-Net run: pooled t-test
  control    with one run in the second group (prediction-interval form),
             t = (mean - x) / (s * sqrt(1 + 1/n)), n - 1 degrees of freedom,
             two-sided. It assumes nnU-Net's run-to-run SD equals MedNeXt's.
Intervals are two-sided 95% t intervals, unadjusted and descriptive. The
wording each outcome licenses is generated from a table fixed in advance
(WORDING below), so every sentence follows from a condition.

Tumour Dice is descriptive. A class is scored only on cases whose reference
contains it: nnU-Net's own mean gives Dice 0 on a tumour-free case if the
network predicts any tumour voxel and leaves the case out if it predicts none,
so two runs would be averaged over different case sets. False detections on
the 3 tumour-free cases are reported separately, as counts of cases and voxels,
and nnU-Net's own mean is kept alongside. The case-level Wilcoxon signed-rank p
is reported as a secondary number only: on two identically configured runs it
gave p = 0.049 (results/variance_pilot.json).

COST. Parameters are exact. FLOPs count convolutions only and are read from
the cost files named below, whose gflops field charges transposed convolutions
once per output voxel (the paper's FLOPs come from placement_flops.json).
Training step time, training peak memory and inference time on the same batch
of two patches come from repeated invocations of
bench_receptive_field.py (files receptive_field_cost_<series>_r<i>.json), as
mean and SD over the invocations. Whole-volume inference time is the validation
prediction time each replicate run logs (final checkpoint saved to "finished
prediction", 27 volumes with mirroring and export), per arm and per GPU. "Less"
or "more" is used only when a difference exceeds twice the larger of the two
SDs; otherwise the costs are equal within measurement.

Usage:
  python bench/analyze_training_study.py
"""
import json
import math
import re
import statistics as st
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path

from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))
from benchenv import results_dir
from analyze_variance_pilot import wilcoxon_signed_rank, CLASS_NAMES, TARGET_EFFECT

RESULTS = ROOT / "results"
VALIDATION = RESULTS / "validation"
LOGS = RESULTS / "logs"
ALPHA = 0.05
DESIGN_EFFECT = TARGET_EFFECT        # 0.002 liver Dice
MARGIN = DESIGN_EFFECT / 2           # family B non-inferiority margin, 0.001

P = "nnUNetTrainerV2_MedNeXt_B_"
CHAINS = {
    1: {"base": P + "k3_150ep_s1", "continued": P + "place_3_3_3_3_continued_150ep",
        "3-5-5-7": P + "place_3_5_5_7_150ep", "5-5-5-5": P + "place_5_5_5_5_150ep"},
    **{c: {"base": P + f"k3_150ep_s{s}",
           "continued": P + f"place_3_3_3_3_continued_150ep_from_s{s}",
           "3-5-5-7": P + f"place_3_5_5_7_150ep_from_s{s}",
           "5-5-5-5": P + f"place_5_5_5_5_150ep_from_s{s}"}
       for c, s in ((2, 3), (3, 4))},
}
SEEDS = {1: 1, 2: 3, 3: 4}
SINGLE = {"3-3-5-5": P + "place_3_3_5_5_150ep",
          "3-5-5-7 scratch": P + "place_3_5_5_7_scratch_150ep",
          "nnU-Net": "nnUNetTrainerV2_150ep"}
ARM_INIT = {"base": "trained", "continued": "continued", "3-5-5-7": "UpKern",
            "5-5-5-5": "UpKern"}
# trainer -> (placement, initialization, chain)
RUNS = {
    **{CHAINS[c][a]: ("3-3-3-3" if a in ("base", "continued") else a, ARM_INIT[a], c)
       for c in CHAINS for a in CHAINS[c]},
    SINGLE["3-3-5-5"]: ("3-3-5-5", "UpKern", 1),
    SINGLE["3-5-5-7 scratch"]: ("3-5-5-7", "scratch", 1),
    SINGLE["nnU-Net"]: ("nnU-Net", "trained", 1),
}
FAMILY_A = ("3-5-5-7", "5-5-5-5")
FAMILY_B = ("3-5-5-7", "continued")


# ---------------------------------------------------------------- per run

def load(path):
    """Per case: {class: (dice, reference voxels, predicted voxels)}, and nnU-Net's mean."""
    d = json.load(open(path))
    cases = {}
    for case in d["results"]["all"]:
        cases[Path(str(case["reference"])).name] = {
            k: (v["Dice"], v["Total Positives Reference"], v["Total Positives Test"])
            for k, v in case.items() if k.isdigit() and isinstance(v, dict)}
    nnunet_mean = {k: v["Dice"] for k, v in d["results"]["mean"].items() if k.isdigit()}
    return cases, nnunet_mean


def present(run, cls):
    """Cases whose reference contains the class; Dice is defined on all of them."""
    return {k: v[cls][0] for k, v in run.items() if cls in v and v[cls][1] > 0}


def false_detections(run, cls):
    """Cases without the class in the reference where the network predicted it."""
    hits = [v[cls][2] for v in run.values() if cls in v and v[cls][1] == 0 and v[cls][2] > 0]
    return {"cases": len(hits), "voxels": sum(hits)}


def mean_dice(run, cls):
    vals = list(present(run, cls).values())
    return st.mean(vals) if vals else None


def paired(run, base, cls):
    a, b = present(run, cls), present(base, cls)
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    return {"n": len(keys), "delta": st.mean(diffs) if diffs else None,
            "p": wilcoxon_signed_rank(diffs)}


def pilot_spread(n_present):
    """Seed spread per class of the two-run variance pilot, on this script's case rule.

    Descriptive only. The pilot records per class the spread of its pair and
    the number of cases that pair averaged over (spread, n_used): cases scored
    in both runs, which for tumour included tumour-free cases where both runs
    scored 0. Every case that contains the class is scored in every run, so the
    pilot's set is those cases plus tumour-free ones contributing a difference
    of exactly zero. The summed difference is therefore the same on both rules
    and only the divisor changes, which converts the spread exactly.
    """
    d = json.load(open(RESULTS / "variance_pilot.json"))
    out = {}
    for cls, v in d["classes"].items():
        spread = v["spread"] if "spread" in v else v["worst_spread"]
        n_used = v.get("n_used", n_present.get(cls))
        out[cls] = spread * n_used / n_present[cls] if n_present.get(cls) else spread
    return out


# ---------------------------------------------------------------- statistics

def describe(xs):
    """Values, mean, SD and the two-sided 95% t interval (n >= 2)."""
    n = len(xs)
    out = {"n": n, "values": xs, "mean": st.mean(xs) if xs else None,
           "sd": None, "ci95": None}
    if n >= 2:
        sd = st.stdev(xs)
        half = student_t.ppf(1 - ALPHA / 2, n - 1) * sd / math.sqrt(n)
        out.update(sd=sd, ci95=[out["mean"] - half, out["mean"] + half])
    return out


def p_greater(xs, null):
    """One-sided one-sample t-test p for H1: mean > null; None below n = 2."""
    n = len(xs)
    if n < 2:
        return None
    sd = st.stdev(xs)
    if sd == 0:
        return 0.0 if st.mean(xs) > null else 1.0
    return float(student_t.sf((st.mean(xs) - null) / (sd / math.sqrt(n)), n - 1))


def holm(ps):
    """Holm-adjusted p per key; untested (None) enters as 1, family size len(ps)."""
    m = len(ps)
    order = sorted(ps, key=lambda k: 1.0 if ps[k] is None else ps[k])
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        p = 1.0 if ps[k] is None else ps[k]
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def contrast(liver, arm, ref, runs, chains):
    """arm minus ref in every chain where both runs completed."""
    per_chain = {}
    for c in chains:
        a, b = CHAINS[c][arm], CHAINS[c][ref]
        if a in liver and b in liver:
            per_chain[c] = {
                "liver": liver[a] - liver[b],
                "tumor": mean_dice(runs[a], "2") - mean_dice(runs[b], "2"),
                "wilcoxon_p": {CLASS_NAMES[k]: paired(runs[a], runs[b], k)["p"]
                               for k in ("1", "2")}}
    d = [v["liver"] for v in per_chain.values()]
    return per_chain, d


def family_a(liver, runs):
    out = {}
    for arm in FAMILY_A:
        per_chain, d = contrast(liver, arm, "continued", runs, CHAINS)
        r = {"per_chain": per_chain, "liver": describe(d), "p": p_greater(d, 0.0),
             "tumor": describe([v["tumor"] for v in per_chain.values()])}
        n = len(d)
        if n >= 2:
            se = st.stdev(d) / math.sqrt(n)
            r["minimum_resolvable_effect"] = student_t.ppf(1 - ALPHA / 2, n - 1) * se
            r["upper95_one_sided"] = st.mean(d) + student_t.ppf(1 - ALPHA, n - 1) * se
            r["excludes_design_effect"] = r["upper95_one_sided"] < DESIGN_EFFECT
        else:
            r.update(minimum_resolvable_effect=None, upper95_one_sided=None,
                     excludes_design_effect=None)
        out[arm] = r
    adj = holm({a: out[a]["p"] for a in FAMILY_A})
    for a in FAMILY_A:
        out[a]["p_holm"] = adj[a]
        out[a]["resolved"] = out[a]["p"] is not None and adj[a] < ALPHA
    return out


def family_b(liver, runs):
    out = {}
    for arm in FAMILY_B:
        per_chain, e = contrast(liver, arm, "5-5-5-5", runs, CHAINS)
        out[arm] = {"per_chain": per_chain, "liver": describe(e),
                    "p": p_greater(e, -MARGIN),
                    "tumor": describe([v["tumor"] for v in per_chain.values()])}
        n = len(e)
        # Descriptive: the unadjusted one-sided 95% lower bound of the mean
        # difference; it lies above -MARGIN exactly when the unadjusted test rejects.
        out[arm]["lower95_one_sided"] = (st.mean(e) - student_t.ppf(1 - ALPHA, n - 1)
                                         * st.stdev(e) / math.sqrt(n)) if n >= 2 else None
    adj = holm({a: out[a]["p"] for a in FAMILY_B})
    for a in FAMILY_B:
        out[a]["p_holm"] = adj[a]
        out[a]["passes"] = out[a]["p"] is not None and adj[a] < ALPHA
    return out


def positive_control(liver):
    bases = [liver[CHAINS[c]["base"]] for c in CHAINS if CHAINS[c]["base"] in liver]
    x = liver.get(SINGLE["nnU-Net"])
    out = {"bases": describe(bases), "nnunet": x, "t": None, "p": None, "passes": None}
    n = len(bases)
    if n >= 2 and x is not None:
        s = st.stdev(bases)
        tval = (st.mean(bases) - x) / (s * math.sqrt(1 + 1 / n))
        p = float(2 * student_t.sf(abs(tval), n - 1))
        out.update(t=tval, df=n - 1, p=p, passes=p < ALPHA)
    return out


# ---------------------------------------------------------------- wording

def fmt_p(p):
    return f"{p:.2g}" if p is not None else "n/a"


def wording(fa, fb, pc):
    """The sentence each outcome licenses, from the table fixed before the data."""
    rows = []
    for arm, label in (("5-5-5-5", "Uniform enlargement improves on kernel 3"),
                       ("3-5-5-7", "3-5-5-7 improves on kernel 3")):
        r, n = fa[arm], fa[arm]["liver"]["n"]
        if n < 2:
            w = "not tested (one run)" if n == 1 else "no completed chain"
        elif r["resolved"]:
            w = f"resolved (Holm, one-sided, α = 0.05, n = {n}, adjusted p = {fmt_p(r['p_holm'])})"
        else:
            w = f"not resolved (Holm, one-sided, α = 0.05, n = {n})"
        rows.append({"statement": label, "condition": f"{arm} resolved in family A",
                     "met": bool(r["resolved"]), "wording": w})

    k3, q = fb["continued"], fb["3-5-5-7"]
    n = k3["liver"]["n"]
    if n < 2:
        w = "not tested (one run)" if n == 1 else "no completed chain"
    elif k3["passes"]:
        w = (f"kernel 3 is within 0.001 liver Dice of uniform enlargement (Holm, "
             f"one-sided, α = 0.05, n = {n}, adjusted p = {fmt_p(k3['p_holm'])})")
    else:
        w = "not established"
    rows.append({"statement": "Kernel 3 is within 0.001 liver Dice of uniform enlargement",
                 "condition": "continued kernel 3 passes family B",
                 "met": bool(k3["passes"]), "wording": w})

    nq, nk = q["liver"]["n"], k3["liver"]["n"]
    met = bool(q["passes"] and not k3["passes"] and nk >= 2)
    if nq < 2:
        w = "not tested (one run)" if nq == 1 else "no completed chain"
    elif nk < 2:
        w = "not tested (reference has one run)"
    elif met:
        w = (f"3-5-5-7 retains uniform enlargement's liver accuracy to within 0.001 "
             f"liver Dice (Holm, one-sided, α = 0.05, n = {nq}, adjusted p = "
             f"{fmt_p(q['p_holm'])})")
    elif q["passes"]:
        w = ("3-5-5-7 and kernel 3 are both within 0.001 liver Dice of uniform "
             "enlargement; the test does not separate them")
    else:
        w = "3-5-5-7's closeness to uniform enlargement is not established"
    rows.append({"statement": "3-5-5-7 retains uniform enlargement's liver accuracy "
                              "to within 0.001 liver Dice",
                 "condition": "3-5-5-7 passes family B, and continued kernel 3 fails "
                              "family B with n >= 2",
                 "met": met, "wording": w})

    rows.append({"statement": "3-3-5-5", "condition": "none; one run", "met": None,
                 "wording": "not tested (one run); its difference is given as a number only"})
    rows.append({"statement": "Training strategy (UpKern against scratch at equal budget)",
                 "condition": "none; the scratch arm has one run, its base trained on "
                              "another GPU type", "met": None,
                 "wording": "descriptive numbers only"})

    for arm in FAMILY_A:
        r, n = fa[arm], fa[arm]["liver"]["n"]
        if n < 2:
            w = "not tested (one run)" if n == 1 else "no completed chain"
        elif r["excludes_design_effect"]:
            w = f"a gain of 0.002 is excluded (one-sided 95%, unadjusted, n = {n})"
        else:
            w = f"a gain of 0.002 is not excluded (one-sided 95%, unadjusted, n = {n})"
        rows.append({"statement": f"A gain as large as the design effect (0.002) is "
                                  f"excluded for {arm}",
                     "condition": "one-sided 95% upper bound below 0.002",
                     "met": bool(r["excludes_design_effect"]), "wording": w})

    n = pc["bases"]["n"]
    if pc["p"] is None:
        w = "no test (one kernel 3 base)" if n == 1 else "no test"
    elif pc["passes"]:
        w = f"differs (prediction-interval t-test, n = {n} against one run, p = {fmt_p(pc['p'])})"
    else:
        w = f"not distinguished (prediction-interval t-test, n = {n} against one run)"
    rows.append({"statement": "MedNeXt kernel 3 and nnU-Net differ (positive control)",
                 "condition": "prediction-interval t-test, two-sided p below 0.05",
                 "met": bool(pc["passes"]), "wording": w})
    return rows


# ---------------------------------------------------------------- cost

def cost_rule(a, b):
    """'less', 'more' or 'equal within measurement' for a against b (mean, sd)."""
    if a["sd"] is None or b["sd"] is None:
        return "not compared (single value)"
    diff = a["mean"] - b["mean"]
    if abs(diff) > 2 * max(a["sd"], b["sd"]):
        return "less" if diff < 0 else "more"
    return "equal within measurement"


def cost_repeats():
    """Repeated cost benchmark invocations, grouped by series, then placement."""
    series = {}
    for f in sorted(RESULTS.glob("receptive_field_cost_*_r[0-9]*.json")):
        name = re.sub(r"_r\d+$", "", f.stem[len("receptive_field_cost_"):])
        for row in json.load(open(f)):
            series.setdefault(name, {}).setdefault(row["placement"], []).append(row)
    out = {}
    for name, by in series.items():
        gpus = {r["gpu"] for rows in by.values() for r in rows}
        table = {}
        for p, rows in by.items():
            table[p] = {"invocations": len(rows),
                        "params_m": rows[0]["params_m"], "gflops": rows[0]["gflops"],
                        **{m: describe([r[m] for r in rows])
                           for m in ("train_ms", "train_gb", "infer_ms")}}
        verdicts = {}
        for m in ("train_ms", "train_gb", "infer_ms"):
            verdicts[m] = {f"{a} vs {b}": cost_rule(table[a][m], table[b][m])
                           for a, b in combinations(table, 2)}
            lowest = [a for a in table
                      if all(cost_rule(table[a][m], table[b][m]) == "less"
                             for b in table if b != a)]
            verdicts[m]["cheapest"] = lowest[0] if lowest else None
        out[name] = {"gpu": sorted(gpus), "placements": table, "rule": verdicts}
        short = {p: v["invocations"] for p, v in table.items() if v["invocations"] != 5}
        if short or len(gpus) != 1:
            print(f"WARNING cost series {name}: invocations {short or 'all 5'}, GPUs {sorted(gpus)}; "
                  "expected 5 invocations on one GPU")
    return out


def prediction_seconds(log):
    """Validation prediction time: last checkpoint save to 'finished prediction'."""
    stamp = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+): (.*)$")
    last_save = done = None
    for line in open(log, errors="replace"):
        if line.startswith("=== session "):
            last_save = None  # never time a prediction from another session's save
            continue
        m = stamp.match(line.strip())
        if not m:
            continue
        t, msg = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f"), m.group(2)
        if msg.startswith("done, saving took"):
            last_save = t
        elif msg.startswith("finished prediction"):
            done = t
            break
    return (done - last_save).total_seconds() if done and last_save else None


def whole_volume_times():
    """Per arm and GPU: mean and SD of the replicate runs' prediction time."""
    out = {}
    for c in CHAINS:
        if c == 1:
            continue  # chain 1 ran on two different GPU types
        for arm, trainer in CHAINS[c].items():
            log = LOGS / f"{trainer}_training_log.txt"
            host = VALIDATION / f"{trainer}_host.txt"
            if not log.exists():
                continue
            secs = prediction_seconds(log)
            gpu = host.read_text().strip() if host.exists() else "unrecorded"
            if secs is not None:
                out.setdefault(arm, {}).setdefault(gpu, []).append(secs)
    return {arm: {gpu: describe(v) for gpu, v in by.items()} for arm, by in out.items()}


# ---------------------------------------------------------------- main

def legacy_cost_table():
    cost = {r["placement"]: r for r in json.load(open(RESULTS / "receptive_field_cost.json"))}
    erf = {r["placement"]: r for r in json.load(open(RESULTS / "effective_receptive_field.json"))}
    base = cost["3-3-3-3"]["train_ms"]
    return {p: {"train_cost": cost[p]["train_ms"] / base,
                "rf_theoretical": erf[p]["theoretical"], "rf_mass90_noise_input": erf[p]["mass90"]}
            for p in cost if p in erf}


def show(label, r):
    d = r["liver"]
    if d["n"] == 0:
        return f"  {label:<26} no completed chain"
    s = f"  {label:<26} n={d['n']}  mean {d['mean']:+.4f}"
    if d["sd"] is not None:
        s += f"  sd {d['sd']:.4f}  95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
    return s


def main():
    found = {t: VALIDATION / f"{t}_summary.json" for t in RUNS}
    found = {t: p for t, p in found.items() if p.exists()}
    base1 = CHAINS[1]["base"]
    if base1 not in found:
        print(f"baseline summary missing: {VALIDATION / (base1 + '_summary.json')}")
        return 1
    loaded = {t: load(p) for t, p in found.items()}
    runs = {t: v[0] for t, v in loaded.items()}
    liver = {t: mean_dice(r, "1") for t, r in runs.items()}
    spread = pilot_spread({c: len(present(runs[base1], c)) for c in ("1", "2")})
    costs = legacy_cost_table()
    classes = ["1", "2"]

    # Per run, against its own chain's kernel 3 base.
    print(f"{len(runs)} of {len(RUNS)} runs evaluated\n")
    print(f"{'run':<28}{'liver':>9}{'vs base':>9}{'tumour':>9}{'vs base':>9}")
    rows = []
    for t, (placement, init, chain) in RUNS.items():
        if t not in runs:
            continue
        base = CHAINS[chain]["base"]
        name = placement if init in ("trained", "UpKern") else f"{placement} {init}"
        row = {"trainer": t, "placement": placement, "init": init, "chain": chain,
               "seed": SEEDS[chain], "n_cases": len(runs[t]), **costs.get(placement, {})}
        line = f"{name + f' (chain {chain})':<28}"
        for cls in classes:
            m = mean_dice(runs[t], cls)
            row[f"dice_{CLASS_NAMES[cls]}"] = m
            row[f"nnunet_mean_{CLASS_NAMES[cls]}"] = loaded[t][1].get(cls)
            row[f"false_detections_{CLASS_NAMES[cls]}"] = false_detections(runs[t], cls)
            if t == base or base not in runs:
                line += f"{m:>9.4f}{'':>9}"
                continue
            r = paired(runs[t], runs[base], cls)
            row[CLASS_NAMES[cls]] = r
            line += f"{m:>9.4f}{r['delta']:>+9.4f}"
        rows.append(row)
        print(line)

    fa, fb, pc = family_a(liver, runs), family_b(liver, runs), positive_control(liver)

    print("\nFamily A, placement minus continued kernel 3 (liver Dice)")
    for arm in FAMILY_A:
        r = fa[arm]
        extra = ""
        if r["p"] is not None:
            extra = (f"\n  {'':<26} p {fmt_p(r['p'])}  Holm {fmt_p(r['p_holm'])}  "
                     f"MRE {r['minimum_resolvable_effect']:.4f}  "
                     f"upper95 {r['upper95_one_sided']:+.4f}")
        print(show(arm, r) + extra)
    print(f"\nFamily B, minus 5-5-5-5 (liver Dice), margin {MARGIN}")
    for arm in FAMILY_B:
        r = fb[arm]
        extra = (f"  p {fmt_p(r['p'])}  Holm {fmt_p(r['p_holm'])}  "
                 f"lower95 {r['lower95_one_sided']:+.4f}") if r["p"] is not None else ""
        print(show(arm, r) + extra)
    b = pc["bases"]
    print(f"\nPositive control: kernel 3 bases n={b['n']} mean {b['mean']:.4f}, "
          f"nnU-Net {pc['nnunet'] if pc['nnunet'] is None else round(pc['nnunet'], 4)}, "
          f"p {fmt_p(pc['p'])}")

    # Descriptive numbers the design does not test.
    c1 = CHAINS[1]
    single = {}
    if SINGLE["3-3-5-5"] in liver and c1["continued"] in liver:
        single["3-3-5-5 minus continued (chain 1)"] = liver[SINGLE["3-3-5-5"]] - liver[c1["continued"]]
    if SINGLE["3-5-5-7 scratch"] in liver:
        single["3-5-5-7 scratch minus kernel 3 base (chain 1)"] = (
            liver[SINGLE["3-5-5-7 scratch"]] - liver[base1])
    strategy = {"scratch_minus_base_chain1": single.get(
                    "3-5-5-7 scratch minus kernel 3 base (chain 1)"),
                "upkern_minus_continued": fa["3-5-5-7"]["liver"]}
    pilot = json.load(open(RESULTS / "variance_pilot.json"))["classes"]["1"]["pairs"][0]
    k3_runs = [pilot["mean_a"], pilot["mean_b"]] + [
        liver[CHAINS[c]["base"]] for c in CHAINS if CHAINS[c]["base"] in liver]
    yardstick = {"runs": "variance pilot seeds 1 and 2, and the chain bases",
                 **describe(k3_runs)}
    host = {"3-5-5-7, chains 2 and 3 only": describe(
        [v["liver"] for c, v in fa["3-5-5-7"]["per_chain"].items() if c != 1])}
    for k, v in single.items():
        print(f"  {k}: {v:+.4f}  (one run, not tested)")
    sd = yardstick["sd"]
    print(f"  kernel 3 150-epoch runs, SD of liver means: "
          f"{'n/a' if sd is None else f'{sd:.4f}'} over {yardstick['n']} runs (descriptive)")

    words = wording(fa, fb, pc)
    print("\nWording licensed by the outcome:")
    for w in words:
        print(f"  {w['statement']}: {w['wording']}")

    costs_rep = cost_repeats()
    wv = whole_volume_times()
    for name, s in costs_rep.items():
        print(f"\nCost series {name} ({', '.join(s['gpu'])}): cheapest train step "
              f"{s['rule']['train_ms']['cheapest']}")

    json.dump({
        "design": {"alpha": ALPHA, "design_effect": DESIGN_EFFECT, "margin": MARGIN,
                   "chains": {c: {"seed": SEEDS[c], **CHAINS[c]} for c in CHAINS}},
        "pilot_spread": {CLASS_NAMES[c]: spread[c] for c in classes},
        "rows": rows,
        "family_a": fa, "family_b": fb, "positive_control": pc,
        "single_runs": single, "training_strategy": strategy,
        "kernel3_yardstick": yardstick, "host_sensitivity": host,
        "wording": words,
        "cost_repeats": costs_rep, "whole_volume_seconds": wv,
        # chain 1 only: case-level paired tests against chain 1's continued run
        "upkern_vs_continued": {
            arm: {CLASS_NAMES[k]: paired(runs[CHAINS[1][arm]], runs[c1["continued"]], k)
                  for k in classes}
            for arm in ("3-5-5-7", "5-5-5-5") if CHAINS[1][arm] in runs and c1["continued"] in runs}
        | ({"3-3-5-5": {CLASS_NAMES[k]: paired(runs[SINGLE["3-3-5-5"]], runs[c1["continued"]], k)
                        for k in classes}}
           if SINGLE["3-3-5-5"] in runs and c1["continued"] in runs else {}),
    }, open(results_dir() / "training_study.json", "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
