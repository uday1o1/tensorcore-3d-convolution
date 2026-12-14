"""Checks the numbers listed in CLAIMED, quoted outside the paper, against the data.

README.md, src/README.md and code comments quote numbers from results/ and three
numbers taken from published papers (1.4, 0.0022 and 0.0024), checked against
the values cited in paper/make_numbers.py; CLAIMED lists the ones checked here.
Each entry in CLAIMED names the file that quotes a number, the text as printed
there, and where the value comes from: a macro of paper/make_numbers.py, which
computes every result number the paper prints from results/, or a value
recomputed here from the committed JSON and logs. An entry passes when the file still contains the
text and the text agrees with the value: a macro's value must appear in it as a
whole number, and a recomputed value, printed the same way, must equal it, so a
number that drifts from the data, or prose that drifts from the table below,
shows as MISMATCH.

No GPU or dataset needed:  python bench/verify_reported_numbers.py
"""
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper"))
import make_numbers  # noqa: E402

# (file quoting the number, text as printed there, source of the value)
CLAIMED = [
    # README.md, what the project finds
    ("README.md", "reports 1.4 times", "macro WcPaperClaimRatio"),
    ("README.md", "all 29 configurations", "macro WcGenericConfigs"),
    ("README.md", "(10 2D layers,\n  and 10 3D layers of which 9", "generic layer counts"),
    ("README.md", "at 2.34 times", "macro WcNetSlowdown"),
    ("README.md", "and 3.9 times its memory", "macro WcNetMemoryRatio"),
    ("README.md", "would run at 0.65 times", "charged ratio, reference host"),
    ("README.md", "in 2 of 60 depthwise", "depthwise wins of 60"),
    ("README.md", "and 0 of 60 on an RTX 4090", "depthwise wins of 60, RTX 4090"),
    ("README.md", "(3-5-5-7) takes 1.26", "macro CostStepRatioDeep"),
    ("README.md", "which takes 1.96 times", "macro CostStepRatioUni"),
    ("README.md", "take 1.90 and 3.12 times", "mirrored step ratios"),
    ("README.md", "on the 27 fold 0 cases", "macro ValCases"),
    ("README.md", "gain +0.00031 and\n  +0.00030 liver Dice", "trained gains"),
    ("README.md", "Holm-adjusted p = 0.26 for both", "trained Holm p"),
    ("README.md", "A gain of 0.002, the size", "macro DesignEffect"),
    ("README.md", "at margin 0.001 against 5-5-5-5", "macro Margin"),
    ("README.md", "(1.13 on the other RTX 3090, Host 1", "macro WcHostOneChargedRatio"),
    ("README.md", "large kernels (26 of 60 dense", "dense wins of 60"),
    ("README.md", "11 of the 12 at 240 channels", "wide wins"),
    ("README.md", "3-5-5-7 reaches 3.9 voxels further", "macro ReachLeadDeepMean"),
    ("README.md", "(+2.7 to +4.6 in each chain)", "trained reach lead range"),
    ("README.md", "(0.0022 and 0.0024,", "MedNeXt gains"),
    ("README.md", "peaks at\n20.13 GB of allocated GPU memory", "macro CostMemKthree"),
    ("README.md", "spans 5.2 to 5.5 hours for kernel 3, 5.8 to 5.9 for\n3-5-5-7 and 8.3 to 8.5 for 5-5-5-5", "run hours"),
    ("README.md", "one chain is about\n25 GPU-hours", "chain hours"),
    # src/README.md, windowed convolution against cuDNN on the RTX 3090
    ("src/README.md", "in all 12 grid shapes", "kernel 3 losses of 12"),
    ("src/README.md", "in 7 of 8 held-out shapes, the eighth at 1.009", "held-out kernel 3"),
    ("src/README.md", "by a factor of 1.1 to 1.9", "kernel 3 loss range"),
    ("src/README.md", "it is 2.34x", "macro WcNetSlowdown"),
    ("src/README.md", "on 3.9x the memory", "macro WcNetMemoryRatio"),
    ("src/README.md", "in 11 of the 12 shapes measured, the twelfth at parity (0.997),\n"
                      "the largest margin 1.68x", "wide shapes"),
    ("src/README.md", "is 2.36x", "best dense ratio"),
    ("src/README.md", "# 1.20x cuDNN on the RTX 3090, 0.94x on the RTX 4090", "example layer"),
    # code comments
    ("src/dispatch.py", "always-cuDNN sits 1.132x", "geo gap always cuDNN"),
    ("src/dispatch.py", "always-windowed\nsits 1.160x", "geo gap always windowed"),
    ("src/dispatch.py", "in 52 of the 60 dense shapes", "rule agreements of 60"),
    ("src/dispatch.py", "in 19 of the 24 shapes at kernel size 9", "wins at k >= 9"),
    ("bench/compare_devices.py", "averaging 1.030 against cuDNN on backward while averaging "
                                 "0.940 on forward", "training geo ratios"),
    ("bench/bench_dispatch.py", "beats always-cuDNN by 0.01 percent", "held-out rule margin, RTX 4090"),
    ("bench/bench_effective_receptive_field.py", "151 to 371 voxels", "theoretical receptive fields"),
    ("bench/analyze_training_study.py", "gave p = 0.049", "pilot tumour p"),
]


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def rule(r):
    """The decision rule from src/dispatch.py, restated for independence."""
    if r["k"] <= 3:
        return False
    if r["C"] >= 240 and r["k"] >= 5:
        return True
    return r["k"] >= 9


def geo_gap(rows, pick):
    """Geometric mean of (policy time / best possible time) over rows."""
    return math.exp(sum(
        math.log((r["win_ms"] if pick(r) else r["cudnn_ms"])
                 / min(r["cudnn_ms"], r["win_ms"])) for r in rows) / len(rows))


def run_hours():
    """Wall time of each chain 2 and 3 run, first to last log line of every
    training session, from the training logs the setup script copies."""
    stamp = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+): ")
    arms = {"k3": "k3_150ep_s{}", "continued": "place_3_3_3_3_continued_150ep_from_s{}",
            "3-5-5-7": "place_3_5_5_7_150ep_from_s{}", "5-5-5-5": "place_5_5_5_5_150ep_from_s{}"}
    out = {}
    for arm, name in arms.items():
        for seed in (3, 4):
            log = ROOT / "results" / "logs" / f"nnUNetTrainerV2_MedNeXt_B_{name.format(seed)}_training_log.txt"
            total, first, last = 0.0, None, None
            for line in [*log.read_text(errors="replace").splitlines(), "=== session end"]:
                if line.startswith("=== session "):
                    if first:
                        total += (last - first).total_seconds()
                    first = last = None
                elif m := stamp.match(line):
                    last = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f")
                    first = first or last
            out.setdefault(arm, []).append(total / 3600)
    return out


def computed():
    """{source: text} for every source in CLAIMED, printed as the files print it."""
    macros = {}
    for section in make_numbers.SECTIONS:
        section(macros)
    out = {f"macro {k}": str(v) for k, v in macros.items()}

    grid = load("crossover_map_rtx3090.json")
    dense = [r for r in grid if r.get("mode", "dense") == "dense"]
    depth = [r for r in grid if r.get("mode") == "depthwise"]
    held = load("dispatch_heldout_rtx3090.json")
    held4 = load("dispatch_heldout_rtx4090.json")
    grid4 = [r for r in load("crossover_map_rtx4090.json") if r.get("mode", "dense") == "dense"]
    wins = lambda rows: sum(r["ratio"] > 1 for r in rows)

    out["depthwise wins of 60"] = f"in {wins(depth)} of {len(depth)} depthwise"
    depth4 = [r for r in load("crossover_map_rtx4090.json") if r.get("mode") == "depthwise"]
    out["depthwise wins of 60, RTX 4090"] = f"and {wins(depth4)} of {len(depth4)} on an RTX 4090"
    out["charged ratio, reference host"] = f"would run at {macros['WcHostTwoChargedRatio']} times"
    out["mirrored step ratios"] = (f"take {macros['CostStepRatioMirFive']} and "
                                   f"{macros['CostStepRatioMirSeven']} times")

    k3 = [r for r in dense if r["k"] == 3]
    out["kernel 3 losses of 12"] = f"in all {len(k3)} grid shapes" if wins(k3) == 0 else "some win"
    hk3 = [r for r in held if r["k"] == 3]
    won = [r["ratio"] for r in hk3 if r["windowed_actually_faster"]]
    out["held-out kernel 3"] = (f"in {len(hk3) - len(won)} of {len(hk3)} held-out shapes, "
                                f"the eighth at {won[0]:.3f}" if len(won) == 1 else "not one exception")
    out["kernel 3 loss range"] = (f"by a factor of {min(1 / r['ratio'] for r in k3):.1f} to "
                                  f"{max(1 / r['ratio'] for r in k3):.1f}")
    wide = [r for r in dense if r["C"] >= 240 and r["k"] >= 5]
    lost = [r["ratio"] for r in wide if r["ratio"] <= 1]
    out["wide shapes"] = (f"in {wins(wide)} of the {len(wide)} shapes measured, the twelfth at "
                          f"parity ({lost[0]:.3f}),\nthe largest margin "
                          f"{max(r['ratio'] for r in wide):.2f}x" if len(lost) == 1 else "")
    out["best dense ratio"] = f"is {max(r['ratio'] for r in dense):.2f}x"
    out["dense wins of 60"] = f"large kernels ({wins(dense)} of {len(dense)} dense"
    out["generic layer counts"] = (f"({macros['WcGenericTwoDLayers']} 2D layers,\n  and "
                                   f"{macros['WcGenericThreeDLayers']} 3D layers of which "
                                   f"{macros['WcGenericThreeDBoth']}")
    out["wide wins"] = f"{wins(wide)} of the {len(wide)} at 240 channels"
    bare = lambda k: re.sub(r"\\ensuremath\{(.*)\}", r"\1", macros[k])
    out["trained reach lead range"] = (f"({bare('ReachLeadDeepLow')} to "
                                       f"{bare('ReachLeadDeepHigh')} in each chain)")
    out["MedNeXt gains"] = f"({macros['DesignEffectBtcv']} and {macros['DesignEffectAmos']},"
    hours = run_hours()
    span = lambda xs: f"{min(xs):.1f} to {max(xs):.1f}"
    out["run hours"] = (f"spans {span(hours['k3'] + hours['continued'])} hours for kernel 3, "
                        f"{span(hours['3-5-5-7'])} for\n3-5-5-7 and {span(hours['5-5-5-5'])} for 5-5-5-5")
    chains = [sum(hours[k][i] for k in hours) for i in range(2)]
    out["chain hours"] = f"one chain is about\n{round(sum(chains) / 2)} GPU-hours"
    cell = lambda rows: next(r["ratio"] for r in rows if (r["C"], r["sp"], r["k"]) == (60, 64, 9))
    out["example layer"] = (f"# {cell(dense):.2f}x cuDNN on the RTX 3090, "
                            f"{cell(grid4):.2f}x on the RTX 4090")

    out["geo gap always cuDNN"] = f"always-cuDNN sits {geo_gap(dense, lambda r: False):.3f}x"
    out["geo gap always windowed"] = f"always-windowed\nsits {geo_gap(dense, lambda r: True):.3f}x"
    out["rule agreements of 60"] = (f"in {sum(rule(r) == (r['ratio'] > 1) for r in dense)} of "
                                    f"the {len(dense)} dense shapes")
    big = [r for r in dense if r["k"] >= 9]
    out["wins at k >= 9"] = f"in {wins(big)} of the {len(big)} shapes at kernel size 9"

    train = load("training_crossover_rtx3090.json")
    bwd = [(r["step_cudnn_ms"] - r["fwd_cudnn_ms"]) / (r["step_win_ms"] - r["fwd_win_ms"])
           for r in train if r["step_cudnn_ms"] > r["fwd_cudnn_ms"] and r["step_win_ms"] > r["fwd_win_ms"]]
    geo = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
    out["training geo ratios"] = (f"averaging {geo(bwd):.3f} against cuDNN on backward while "
                                  f"averaging {geo([r['fwd_ratio'] for r in train]):.3f} on forward")
    margin = 100 * (geo_gap(held4, lambda r: False) / geo_gap(held4, lambda r: r["rule_says_windowed"]) - 1)
    out["held-out rule margin, RTX 4090"] = f"beats always-cuDNN by {margin:.2f} percent"

    rf = [r["theoretical"] for r in load("effective_receptive_field.json")]
    out["theoretical receptive fields"] = f"{min(rf)} to {max(rf)} voxels"

    fam = load("training_study.json")["family_a"]
    deep, uni = fam["3-5-5-7"], fam["5-5-5-5"]
    out["trained gains"] = (f"gain {deep['liver']['mean']:+.5f} and\n  "
                            f"{uni['liver']['mean']:+.5f} liver Dice")
    p = {f"{r['p_holm']:.2g}" for r in (deep, uni)}
    out["trained Holm p"] = f"Holm-adjusted p = {p.pop()} for both" if len(p) == 1 else "differ"
    tumour = next(c for c in load("variance_pilot.json")["classes"].values() if c["name"] == "tumor")
    out["pilot tumour p"] = f"gave p = {min(r['p'] for r in tumour['pairs']):.3f}"
    return out


def main():
    values = computed()
    ok = True
    print(f"  {'file':<42}{'stated':>36}  computed")
    for path, text, source in CLAIMED:
        body = (ROOT / path).read_text()
        got = values[source]
        if source.startswith("macro "):  # the value, as a whole number, in the text
            good = re.search(rf"(?<![\d.]){re.escape(got)}(?![\d])", text) is not None
        else:
            good = got == text
        present = text in body
        ok &= good and present
        flag = "" if good and present else ("  <-- MISMATCH" if present else "  <-- NOT IN FILE")
        print(f"  {path:<42}{text.replace(chr(10), ' ')[-36:]:>36}  {got.replace(chr(10), ' ')}{flag}")
    print("\n" + ("ALL QUOTED NUMBERS MATCH THE DATA" if ok
                  else "DRIFT BETWEEN THE QUOTED NUMBERS AND THE DATA"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
