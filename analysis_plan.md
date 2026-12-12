# Analysis plan for the replicated placement study

This file fixes how the replicated training runs are analysed and how each
outcome is worded, before any of those runs exists. Its commit precedes the
first replicate summary in `results/validation/`, which the git history shows.
`bench/analyze_training_study.py` implements it, and
`bench/test_training_study_stats.py` checks that implementation against
scipy's own tests.

## Design

MedNeXt-B on MSD Liver (Task003), fold 0, 150 epochs per run, plans
`nnUNetPlansv2.1_trgSp_1x1x1`. Three independent chains, each with its own
kernel 3 base and three runs started from that base's final checkpoint:

| Chain | Base seed | Runs from the base |
|---|---|---|
| 1 | 1 | continued kernel 3, 3-5-5-7 UpKern, 5-5-5-5 UpKern, 3-3-5-5 UpKern |
| 2 | 3 | continued kernel 3, 3-5-5-7 UpKern, 5-5-5-5 UpKern |
| 3 | 4 | continued kernel 3, 3-5-5-7 UpKern, 5-5-5-5 UpKern |

Continued kernel 3 is the kernel 3 network trained again by the UpKern
protocol with nothing enlarged, so it has the same total training as the
UpKern runs. Chain 1 also has two runs that do not start from the base, a
3-5-5-7 network trained from scratch and nnU-Net. 3-3-5-5, scratch 3-5-5-7 and
nnU-Net have one run each. Chains 2 and 3 run on one GPU, base then its three runs, chain 2
complete before chain 3 begins. Each replicate trainer finds its own chain's
base checkpoint and refuses any other.

## Tests

The primary endpoint is liver Dice, the mean over the 27 validation cases.
n is the number of chains in which both runs of a contrast completed; with
all three chains n = 3. A contrast with one completed chain is not tested.

- **Does a larger placement improve on kernel 3?** For 3-5-5-7 and 5-5-5-5,
  d = placement minus continued kernel 3, per chain. One-sided one-sample
  t-test of mean d ≤ 0, n − 1 degrees of freedom, Holm over the two
  placements at α = 0.05.
- **Could a gain the size of MedNeXt's be present?** The one-sided 95% upper
  bound of mean d is compared with 0.002 Dice, MedNeXt-B's mean gain from
  uniform kernel 5 with UpKern over kernel 3 on BTCV and AMOS22, rounded down.
  Unadjusted. The minimum resolvable effect is reported with it.
- **Is a configuration within 0.001 Dice of uniform enlargement?** For
  3-5-5-7 and continued kernel 3, e = configuration minus 5-5-5-5, per chain.
  One-sided t-test of mean e ≤ −0.001, Holm over the two at α = 0.05.
  Continued kernel 3 is the reference, so the test cannot favour the deep
  placement by construction.
- **Positive control.** The three kernel 3 bases against the single nnU-Net
  run, by the pooled t-test with one run in the second group:
  t = (x̄ − x) / (s·√(1 + 1/n)), n − 1 degrees of freedom, two-sided α = 0.05.
  It assumes nnU-Net's run-to-run SD equals MedNeXt kernel 3's.

Every result is reported with its per-chain values, mean, SD, two-sided 95%
interval (unadjusted, descriptive) and n, whatever the verdict. Tumour Dice
over the 24 cases with tumour, false detections on the 3 tumour-free cases and
the case-level Wilcoxon p are reported descriptively. The Wilcoxon test decides
nothing: on two identically configured runs it gave p = 0.049.

## Wording

Each statement is decided on its own condition. The words "no gain", "no
benefit" and "no effect" are not used; an unresolved difference is called
unresolved. A contrast with one completed chain is worded "not tested (one
run)".

| Statement | Condition | Wording if the condition fails |
|---|---|---|
| Uniform enlargement improves on kernel 3 | 5-5-5-5 resolved: Holm-adjusted p below 0.05 | "not resolved (Holm, one-sided, α = 0.05, n = <n>)" |
| 3-5-5-7 improves on kernel 3 | 3-5-5-7 resolved | the same |
| Kernel 3 is within 0.001 liver Dice of uniform enlargement | continued kernel 3 passes the 0.001 test | "not established" |
| 3-5-5-7 retains uniform enlargement's liver accuracy to within 0.001 liver Dice | 3-5-5-7 passes, and continued kernel 3 fails with n ≥ 2 | both pass: "3-5-5-7 and kernel 3 are both within 0.001 liver Dice of uniform enlargement; the test does not separate them". 3-5-5-7 fails: "3-5-5-7's closeness to uniform enlargement is not established" |
| 3-3-5-5 | none, one run | "not tested (one run)", difference given as a number |
| UpKern against training from scratch at equal budget | none, the scratch arm is one run and its base trained on another GPU type | descriptive numbers only |
| A gain of 0.002 is excluded for a placement | its one-sided 95% upper bound is below 0.002 | "a gain of 0.002 is not excluded (one-sided 95%, unadjusted, n = <n>)" |
| MedNeXt kernel 3 and nnU-Net differ | positive control p below 0.05 | "not distinguished (prediction-interval t-test, n = <n> against one run)" |
| X costs less (or more) than Y on a metric | the cost rule below | "equal within measurement" |

## Cost

Parameters and FLOPs are exact and their signed differences are stated as
computed. Training step time, training peak memory and single-patch inference
time are the mean and SD of 5 invocations of
`bench/bench_receptive_field.py --controls --patch 128` on the training GPU.
Whole-volume inference time is each replicate run's logged validation
prediction (27 volumes with mirroring, including export), per arm and GPU.
"Less" or "more" is used only when a difference exceeds twice the larger of
the two SDs; "cheapest" only for a configuration lower than every other on
that metric by this rule, naming the metric. Every difference keeps its sign.

## Expected outcome

From chain 1 alone, d is +0.00033 for both placements, e is −0.000001 for
3-5-5-7 and −0.00033 for continued kernel 3, and the two-run seed pilot's
liver spread is 0.0005. If the chain-to-chain SD is near that spread:

- neither placement resolves against continued kernel 3;
- a 0.002 gain is likely excluded for both: the upper bound is mean
  d + 1.69 SD at n = 3, about 0.0012 at an SD of 0.0005;
- the 0.001 test likely fails for both 3-5-5-7 and continued kernel 3. With a
  true difference of zero it passes only if the chain SD is below about
  0.0004 (Holm's first step) or about 0.0006 (second step). The answer to how much of
  uniform enlargement's accuracy 3-5-5-7 keeps is then the paired interval
  itself.

This is a prediction, not a result. The reported wording follows the table above
whatever the runs show.
