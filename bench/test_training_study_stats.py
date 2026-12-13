"""Checks the training-study tests against independent implementations.

Synthetic chain values go through the same functions analyze_training_study.py
uses, and each result is compared with scipy's own one-sample and two-sample
t-tests and a direct Holm computation. Every wording branch of the fixed table
is exercised except two: the positive control with no test (fewer than two
kernel 3 bases or no nnU-Net run) and the retention statement with exactly one
3-5-5-7 chain. No data or GPU needed:  python bench/test_training_study_stats.py
"""
import math
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_training_study as A

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}")


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


# One-sided one-sample t-test, H1: mean > null.
d = [0.0004, 0.0001, 0.0006]
check("p_greater = scipy ttest_1samp greater",
      close(A.p_greater(d, 0.0), stats.ttest_1samp(d, 0.0, alternative="greater").pvalue))
e = [-0.0002, 0.0001, -0.0004]
check("non-inferiority p = scipy with null -margin",
      close(A.p_greater(e, -A.MARGIN),
            stats.ttest_1samp(e, -A.MARGIN, alternative="greater").pvalue))
check("n = 1 is not tested", A.p_greater([0.001], 0.0) is None)

# Holm, family size fixed at 2.
adj = A.holm({"a": 0.01, "b": 0.04})
check("Holm step 1 doubles the smaller p", close(adj["a"], 0.02))
check("Holm step 2 keeps monotone max", close(adj["b"], 0.04))
adj = A.holm({"a": 0.03, "b": None})
check("untested enters as 1, still doubles the tested p", close(adj["a"], 0.06) and adj["b"] == 1.0)

# Interval and bounds.
r = A.describe(d)
half = stats.t.ppf(0.975, 2) * stats.tstd(d) / math.sqrt(3)
check("two-sided 95% interval", close(r["ci95"][0], r["mean"] - half))

# Positive control: pooled two-sample t with one run in the second group.
bases, x = [0.9642, 0.9638, 0.9647], 0.9546
liver = {A.CHAINS[c]["base"]: v for c, v in zip((1, 2, 3), bases)}
liver[A.SINGLE["nnU-Net"]] = x
pc = A.positive_control(liver)
check("prediction-interval t = scipy pooled ttest_ind",
      close(pc["p"], stats.ttest_ind(bases, [x], equal_var=True).pvalue))

# Families and wording on synthetic chains: liver Dice per chain and arm.
def synth(cont, p3557, p5555):
    liver = {}
    for c in (1, 2, 3):
        liver[A.CHAINS[c]["base"]] = 0.964
        liver[A.CHAINS[c]["continued"]] = cont[c - 1]
        liver[A.CHAINS[c]["3-5-5-7"]] = p3557[c - 1]
        liver[A.CHAINS[c]["5-5-5-5"]] = p5555[c - 1]
    return liver


def run(liver):
    # family_a/family_b read tumour Dice from the runs; give every run one
    # tumour case so only liver varies.
    runs = {t: {"c": {"2": (0.7, 10, 10)}} for t in liver}
    fa, fb = A.family_a(liver, runs), A.family_b(liver, runs)
    return fa, fb, {w["statement"]: w["wording"] for w in A.wording(fa, fb, pc)}


# Large, consistent gains: both placements resolve; 5-5-5-5 far from kernel 3.
fa, fb, w = run(synth([0.965, 0.9652, 0.9648], [0.970, 0.9705, 0.9695], [0.971, 0.9708, 0.9712]))
check("clear gain resolves in family A", fa["5-5-5-5"]["resolved"] and fa["3-5-5-7"]["resolved"])
check("resolved wording", w["Uniform enlargement improves on kernel 3"].startswith("resolved"))
check("kernel 3 not within margin -> not established",
      w["Kernel 3 is within 0.001 liver Dice of uniform enlargement"] == "not established")

# Null with small chain SD: nothing resolves, both within the margin.
fa, fb, w = run(synth([0.9650, 0.9651, 0.9649], [0.9650, 0.9652, 0.9649], [0.9651, 0.9650, 0.9650]))
check("null does not resolve", not fa["3-5-5-7"]["resolved"] and not fa["5-5-5-5"]["resolved"])
check("design effect excluded under a tight null", fa["3-5-5-7"]["excludes_design_effect"])
check("both within margin -> does not separate them",
      w["3-5-5-7 retains uniform enlargement's liver accuracy to within 0.001 liver Dice"]
      .endswith("the test does not separate them"))

# Null with a large chain SD: nothing is established or excluded.
fa, fb, w = run(synth([0.962, 0.967, 0.964], [0.966, 0.961, 0.965], [0.963, 0.966, 0.962]))
check("noisy null: design effect not excluded",
      w["A gain as large as the design effect (0.002) is excluded for 3-5-5-7"]
      .startswith("a gain of 0.002 is not excluded"))
check("noisy null: retention not established",
      w["3-5-5-7 retains uniform enlargement's liver accuracy to within 0.001 liver Dice"]
      == "3-5-5-7's closeness to uniform enlargement is not established")

# Deep placement close to 5-5-5-5, kernel 3 clearly below it.
fa, fb, w = run(synth([0.960, 0.9602, 0.9598], [0.9650, 0.9651, 0.9650], [0.9651, 0.9650, 0.9650]))
check("retention met when only 3-5-5-7 passes",
      w["3-5-5-7 retains uniform enlargement's liver accuracy to within 0.001 liver Dice"]
      .startswith("3-5-5-7 retains"))

# Further branches: an unresolved null, a reference contrast with one chain,
# no completed chain, and the positive control's differs and not-distinguished
# outcomes.
fa, fb, w = run(synth([0.962, 0.967, 0.964], [0.966, 0.961, 0.965], [0.963, 0.966, 0.962]))
check("noisy null: not resolved wording",
      w["Uniform enlargement improves on kernel 3"].startswith("not resolved (Holm"))
liver = synth([0.9650, 0.9651, 0.9649], [0.9650, 0.9652, 0.9649], [0.9651, 0.9650, 0.9650])
for c in (2, 3):
    del liver[A.CHAINS[c]["continued"]]
fa, fb, w = run(liver)
check("reference with one chain -> not tested (reference has one run)",
      w["3-5-5-7 retains uniform enlargement's liver accuracy to within 0.001 liver Dice"]
      == "not tested (reference has one run)")
fa, fb = A.family_a({}, {}), A.family_b({}, {})
w = {x["statement"]: x["wording"] for x in A.wording(fa, fb, pc)}
check("no completed chain", w["3-5-5-7 improves on kernel 3"] == "no completed chain")
check("positive control passes -> differs",
      w["MedNeXt kernel 3 and nnU-Net differ (positive control)"].startswith("differs ("))
liver_pc = {A.CHAINS[c]["base"]: v for c, v in zip((1, 2, 3), bases)}
liver_pc[A.SINGLE["nnU-Net"]] = 0.9641
w = {x["statement"]: x["wording"] for x in A.wording(fa, fb, A.positive_control(liver_pc))}
check("positive control fails -> not distinguished",
      w["MedNeXt kernel 3 and nnU-Net differ (positive control)"].startswith("not distinguished"))

print("\nALL CHECKS PASS" if ok else "\nCHECK FAILED")
sys.exit(0 if ok else 1)
