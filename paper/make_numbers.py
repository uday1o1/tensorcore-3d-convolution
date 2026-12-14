"""Writes numbers.tex: one LaTeX macro for every result number the paper
prints, recomputed from the raw files in results/ each time it runs.

A number printed in a log is already rounded, so it is carried as an interval:
the set of values that print as that text. A value derived from logged numbers
is written only if its whole interval prints the same way, and two records of
the same quantity must have overlapping intervals. Bounds the text states are
checked on unrounded values. A failed check stops the run before numbers.tex
is written.

Each group of results has one function that adds its macros to a dict;
main() runs windowed_convolution and kernel_placement (the list SECTIONS), which call those
functions, and writes the file sorted by macro name. The
figure scripts in figures/ import the loaders below, so each figure is drawn
from the same computation as the text.

Usage:  python paper/make_numbers.py
"""
import json
import math
import re
from functools import cache
from pathlib import Path

PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parent / "results"
LOGS = RESULTS / "logs"
MEAS = LOGS / "measurements"

# conv9, the Im2win benchmark layer: input (256, 64, 56, 56), 64 filters of
# 3x3, stride 1, no padding. Operations count a multiply-add as two.
B, C, H, W, CO, K = 256, 64, 56, 56, 64, 3
OH = H - K + 1
CONV9_GFLOP = 2 * B * CO * OH * OH * C * K * K / 1e9
# Bytes read and written by the window transform: the fp16 input and its
# (B, C, OH, K * W) window buffer.
TRANSFORM_BYTES = 2 * (B * C * H * W + B * C * OH * K * W)


# ---------------------------------------------------------------- helpers

def put(out, name, value):
    """Adds one macro. LaTeX command names are letters only."""
    assert re.fullmatch(r"[A-Z][A-Za-z]+", name), f"bad macro name {name}"
    assert name not in out, f"macro {name} defined twice"
    out[name] = str(value)


def iv(text):
    """The interval of values that print as text: '0.561' -> (0.5605, 0.5615)."""
    mant, _, exp = text.lower().partition("e")
    places = (len(mant.split(".")[1]) if "." in mant else 0) - int(exp or 0)
    half = 0.5 * 10.0 ** -places
    return (float(text) - half, float(text) + half)


def exact(x):
    return (x, x)


def plus(a, b):
    return (a[0] + b[0], a[1] + b[1])


def minus(a, b):
    return (a[0] - b[1], a[1] - b[0])


def over(a, b):
    """a / b for intervals of positive numbers."""
    return (a[0] / b[1], a[1] / b[0])


def meet(*xs):
    """The values consistent with every interval given; they must overlap."""
    lo, hi = max(x[0] for x in xs), min(x[1] for x in xs)
    assert lo <= hi, f"records disagree: {xs}"
    return (lo, hi)


def lowest(xs):
    return (min(x[0] for x in xs), min(x[1] for x in xs))


def highest(xs):
    return (max(x[0] for x in xs), max(x[1] for x in xs))


def geo(xs):
    """Geometric mean of intervals, end by end (it is monotone in each)."""
    return tuple(math.exp(sum(math.log(x[i]) for x in xs) / len(xs)) for i in (0, 1))


def fixed(x, places):
    """x printed at a number of decimal places; all of x must print the same."""
    shrink = 1e-9 * (x[1] - x[0])
    lo, hi = (f"{v:.{places}f}" for v in (x[0] + shrink, x[1] - shrink))
    assert lo == hi, f"{x} prints as {lo} or {hi} at {places} decimals"
    return lo


def sig(x, digits, up=False):
    """x to a number of significant figures, as '3.9e-06'; up rounds away
    from zero, so the text is a valid upper bound on x."""
    if up:
        step = 10.0 ** (math.floor(math.log10(x)) - digits + 1)
        x = math.ceil(x / step) * step
    return f"{x:.{digits - 1}e}"


def latex_sci(text):
    """'1.18e-06' -> 1.18 times ten to the -6, usable in text and math."""
    mant, exp = text.lower().split("e")
    return rf"\ensuremath{{{mant}\times10^{{{int(exp)}}}}}"


def block(path, name="output"):
    """The '# command' or '# output' block of a measurement log."""
    m = re.search(rf"^# {name}\n(.*?)(?=^# (?:command|date|output)\n|\Z)",
                  path.read_text(), re.S | re.M)
    assert m, f"no {name} block in {path.name}"
    return m.group(1)


def one(pattern, text):
    """The groups of the only match of pattern in text."""
    found = re.findall(pattern, text, re.M)
    assert len(found) == 1, f"{pattern!r} matched {len(found)} times"
    return found[0]


def load(name):
    return json.loads((RESULTS / name).read_text())


# ---------------------------------------------------------------- loaders

@cache
def kernel_tflops():
    """Released Im2win conv9 kernel on the first RTX 3090 host, sweep harness,
    best of 30 iterations, TFLOPS."""
    best, mean, gflop, nonzero, total = one(
        r"TFLOPS_best (\S+) TFLOPS_mean (\S+) GFLOP (\S+) nonzero (\d+)/(\d+)",
        block(MEAS / "im2win_conv9_best_mean_30it.log"))
    meet(iv(gflop), exact(CONV9_GFLOP))
    assert nonzero == total, "kernel output not fully populated"
    # The three-methods log restates this run's best and mean.
    best2, mean2 = one(r"im2win \(their harness, their method\): best (\S+)\s+mean (\S+)",
                       block(MEAS / "cudnn_conv9_three_methods.log"))
    meet(iv(mean), iv(mean2))
    return meet(iv(best), iv(best2))


@cache
def cudnn_host_one():
    """cuDNN on conv9, first host, CUDA events, best of 50: (ms text, TFLOPS)."""
    ms, tflops = one(r"cuDNN best-of-50 : (\S+) ms -> (\S+) TFLOPS",
                     block(MEAS / "cudnn_conv9_events_best_of_50.log"))
    return ms, meet(iv(tflops), over(exact(CONV9_GFLOP), iv(ms)))


@cache
def accounting():
    """conv9 with the window materialization charged, per RTX 3090 host:
    intervals in ms for cuDNN, the kernel, the transform and the windowed
    total, and the ratio of cuDNN time to that total.

    Neither accounting run timed the kernel. Each took it as the conv9
    operation count over a throughput constant: on the first host the
    authors' harness figure, 37.1 TFLOPS, and on the second the sweep-harness
    figure from the first host, 37.0 TFLOPS. The windowed total is the one
    the run printed. It must equal the run's kernel time plus the transform,
    and the transform must agree with the bandwidth printed with it.
    """
    def charge(cudnn, kernel, ms, gbps, total, ratio_text, kernel_ratio_text):
        transform = meet(iv(ms), over(exact(TRANSFORM_BYTES / 1e6), iv(gbps)),
                         minus(iv(total), kernel))
        total = meet(iv(total), plus(kernel, transform))
        ratio = over(cudnn, total)
        assert fixed(ratio, 2) == ratio_text, (fixed(ratio, 2), ratio_text)
        assert fixed(over(cudnn, kernel), 2) == kernel_ratio_text
        return dict(cudnn=cudnn, kernel=kernel, transform=transform,
                    total=total, ratio=ratio)

    hosts = {}

    # First host: the logged command holds the kernel time and cuDNN's time
    # (from the events run) as literals.
    log = MEAS / "im2win_gpu_transform_end_to_end.log"
    cmd, out = block(log, "command"), block(log)
    gflop, tflops = one(r"kern_ms = (\S+)/(\S+)", cmd)
    authors = one(r"batch: 256\n(\S+)", block(MEAS / "im2win_conv9_authors_harness_50it.log"))
    meet(iv(gflop), exact(CONV9_GFLOP))
    meet(iv(tflops), over(iv(authors), exact(1000)))
    kernel = meet(iv(one(r"im2win kernel\s*: (\S+) ms", out)), exact(float(gflop) / float(tflops)))
    cudnn_ms = one(r"cudnn_ms = (\S+)", cmd)
    assert cudnn_ms == one(r"cuDNN \(fused\)\s*: (\S+) ms", out) == cudnn_host_one()[0]
    hosts["Host 1"] = charge(iv(cudnn_ms), kernel,
                             one(r"transform MEASURED: (\S+) ms", out),
                             one(r"implied bandwidth: (\S+) GB/s", out),
                             one(r"= windowed total\s*: (\S+) ms", out),
                             one(r"HONEST ratio\s*: (\S+)x", out),
                             one(r"kernel-only ratio : (\S+)x", out))

    # Second host: bench/bench_reproduce_im2win.py, where cuDNN's time is the
    # fastest of its three timing methods.
    out = (LOGS / "reproduce_im2win.log").read_text()
    methods = re.findall(r"^\s+(?:host clock|CUDA events|back to back).*: (\S+) TFLOPS$", out, re.M)
    assert len(methods) == 3
    cudnn = iv(one(r"cuDNN, single fused call\s*:\s*(\S+) ms", out))
    meet(over(exact(CONV9_GFLOP), cudnn), highest([iv(t) for t in methods]))
    # The kernel's throughput is the constant IM2WIN_TFLOPS of the script
    # that wrote this log, which the log prints alongside the kernel time.
    run_ms, run_tflops = one(r"im2win kernel alone\s*:\s*(\S+) ms\s+\((\S+) TFLOPS\)", out)
    const = one(r"^IM2WIN_TFLOPS = (\S+)$", (PAPER.parent / "bench" / "bench_reproduce_im2win.py").read_text())
    assert fixed(exact(float(const)), 1) == run_tflops
    meet(iv(run_tflops), kernel_tflops())
    kernel = meet(iv(run_ms), exact(CONV9_GFLOP / float(const)))
    ms, gbps = one(r"GPU transform: (\S+) ms at (\S+) GB/s", out)
    hosts["Host 2"] = charge(cudnn, kernel, ms, gbps,
                             one(r"= windowed total\s*:\s*(\S+) ms", out),
                             one(r"ratio with full accounting\s*: (\S+)x", out),
                             one(r"ratio as published \(kernel only\): (\S+)x", out))
    return hosts


@cache
def crossover_map():
    """RTX 3090 crossover grid, dense and depthwise rows, each checked against
    the table and summary its run printed."""
    rows = load("crossover_map_rtx3090.json")
    log = (LOGS / "crossover7.log").read_text()
    tables = {"dense": log.split("=== dense ===")[1].split("=== depthwise ===")[0],
              "depthwise": log.split("=== depthwise ===")[1].split("windowed wins in")[0]}
    grid = None
    for mode, table in tables.items():
        printed = {(int(c), int(s), int(k)): rest for c, s, k, *rest in re.findall(
            r"^\s+(\d+)\s+(\d+)\s+(\d+)\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+\[(\S+),(\S+)\]$",
            table, re.M)}
        sel = [r for r in rows if r.get("mode", "dense") == mode]
        keys = {(r["C"], r["sp"], r["k"]) for r in sel}
        assert len(sel) == len(keys) == len(printed) and keys == set(printed)
        grid = grid or keys
        assert keys == grid, "dense and depthwise grids differ"
        for r in sel:
            assert printed[(r["C"], r["sp"], r["k"])] == [
                f"{r[f]:.2f}" for f in ("cudnn_ms", "win_ms", "ratio", "ratio_min", "ratio_max")]
            assert r["ratio"] != 1
        wins, n = map(int, one(rf"^{mode}: windowed wins in (\d+)/(\d+) configurations", log))
        assert (wins, n) == (sum(r["ratio"] > 1 for r in sel), len(sel))
        best = max(sel, key=lambda r: r["ratio"])
        assert re.search(rf"^{mode}: windowed wins.*\n  best: C={best['C']} sp={best['sp']} "
                         rf"k={best['k']} -> {best['ratio']:.2f}x$", log, re.M)
    return rows


# ------------------------------------------------- windowed convolution

def _kernel_level(out):
    """conv9 at the kernel level on both RTX 3090 hosts."""
    kernel = kernel_tflops()
    cudnn_ms, cudnn = cudnn_host_one()
    ratio = over(kernel, cudnn)
    # The events log prints this ratio with the authors' harness figure,
    # 37.1 TFLOPS, in place of the sweep harness's; both give the same text.
    log = block(MEAS / "cudnn_conv9_events_best_of_50.log")
    assert fixed(ratio, 2) == one(r"ratio vs cuDNN best-of-50: (\S+)x", log)
    put(out, "WcHostOneKernelTflops", fixed(kernel, 1))
    put(out, "WcHostOneKernelTflopsAuthors", f"{float(one(r'batch: 256\n(\S+)', block(MEAS / 'im2win_conv9_authors_harness_50it.log'))) / 1000:.1f}")
    put(out, "WcTransformGbps", one(r"^GPU transform: \S+ ms at (\S+) GB/s$", (LOGS / "reproduce_im2win.log").read_text()))
    put(out, "WcHostOneCudnnTflops", fixed(cudnn, 1))
    put(out, "WcHostOneKernelRatio", fixed(ratio, 2))

    # cuDNN on conv9 in fresh processes on the first host.
    fresh = [meet(iv(t), over(exact(CONV9_GFLOP), iv(ms))) for t, ms in re.findall(
        r"fresh process trial: (\S+) TFLOPS \((\S+) ms\)",
        block(MEAS / "cudnn_conv9_fresh_process.log"))]
    assert len(fresh) == 3
    put(out, "WcHostOneCudnnFreshLow", fixed(lowest(fresh), 1))
    put(out, "WcHostOneCudnnFreshHigh", fixed(highest(fresh), 1))

    # Every committed cuDNN conv9 timing on the first host: the events run,
    # the three timing methods, the fresh processes, and the back-to-back
    # timing taken in the generic implementation's run.
    three = block(MEAS / "cudnn_conv9_three_methods.log")
    timed = re.findall(r"best\s+(\S+) mean\s+\S+ TFLOPS\s+\((\S+) ms best\)", three)
    timed += re.findall(r"one sync\s*:\s*(\S+) TFLOPS\s+\((\S+) ms\)", three)
    timed += [one(r"cuDNN conv2d\s*:\s*(\S+) ms ->\s*(\S+) TFLOPS",
                  block(MEAS / "generic_windowed_conv9_anchor.log"))[::-1]]
    assert len(timed) == 4
    runs = [cudnn] + fresh + [meet(iv(t), over(exact(CONV9_GFLOP), iv(ms))) for t, ms in timed]
    put(out, "WcHostOneCudnnSpreadLow", fixed(lowest(runs), 1))
    put(out, "WcHostOneCudnnSpreadHigh", fixed(highest(runs), 1))

    # Second host: 25 fresh cuDNN processes, each also printed to its log.
    procs = load("cudnn_conv9_runs_rtx3090.json")
    lines = re.findall(r"^run\s+(\d+) benchmark=(\w+)\s+events best\s+(\S+)\s+back to back\s+(\S+)"
                       r"\s+host best\s+(\S+) TFLOPS\s+(\d+) kernel", (LOGS / "cudnn_conv9.log").read_text(), re.M)
    assert len(lines) == len(procs)
    for r, line in zip(procs, lines):
        assert list(line) == [str(r["run"]), str(r["benchmark"]), f"{r['events_best_tflops']:.2f}",
                              f"{r['back_to_back_tflops']:.2f}", f"{r['host_best_tflops']:.2f}",
                              str(len(r["kernels"]))]
    events = [r["events_best_tflops"] for r in procs]
    put(out, "WcHostTwoCudnnProcesses", len(procs))
    put(out, "WcHostTwoCudnnKernelSets", len({tuple(r["kernels"]) for r in procs}))
    put(out, "WcHostTwoCudnnTflopsLow", fixed(exact(min(events)), 1))
    put(out, "WcHostTwoCudnnTflopsHigh", fixed(exact(max(events)), 1))
    # Every committed cuDNN conv9 timing on the second host, as for the first:
    # the three timings of each fresh process, the processes alternated with
    # the released kernel, and the reproduction run's three methods.
    pooled = [exact(r[k]) for r in procs
              for k in ("events_best_tflops", "back_to_back_tflops", "host_best_tflops")]
    pooled += [iv(t) for t in re.findall(r"events best\s+(\S+)", (LOGS / "conv9_same_host.log").read_text())]
    repro = re.findall(r"^  (?:host clock|CUDA events|back to back)[^:]*:\s*(\S+) TFLOPS",
                       (LOGS / "reproduce_im2win.log").read_text(), re.M)
    assert len(repro) == 3
    pooled += [iv(t) for t in repro]
    put(out, "WcHostTwoCudnnSpreadLow", fixed(lowest(pooled), 1))
    put(out, "WcHostTwoCudnnSpreadHigh", fixed(highest(pooled), 1))

    # The released kernel alternated with cuDNN, five rounds on the second
    # host; the ratio is taken within a round, against each cuDNN process.
    same = (LOGS / "conv9_same_host.log").read_text()
    kernels, ratios = [], []
    for rnd in re.split(r"^== round \d+ im2win$", same, flags=re.M)[1:]:
        best, nonzero, total = one(r"TFLOPS_best (\S+) .* nonzero (\d+)/(\d+)", rnd)
        assert nonzero == total, "kernel output not fully populated"
        kernels.append(iv(best))
        cud = re.findall(r"events best\s+(\S+)", rnd)
        assert len(cud) == 2
        ratios += [over(iv(best), iv(c)) for c in cud]
    assert len(kernels) == 5
    put(out, "WcHostTwoKernelTflopsLow", fixed(lowest(kernels), 1))
    put(out, "WcHostTwoKernelTflopsHigh", fixed(highest(kernels), 1))
    put(out, "WcHostTwoKernelRatioLow", fixed(lowest(ratios), 2))
    put(out, "WcHostTwoKernelRatioHigh", fixed(highest(ratios), 2))


def _accounting(out):
    """conv9 with the window materialization charged."""
    for host, name in (("Host 1", "One"), ("Host 2", "Two")):
        h = accounting()[host]
        put(out, f"WcHost{name}TransformMs", fixed(h["transform"], 3))
        put(out, f"WcHost{name}WindowedMs", fixed(h["total"], 3))
        put(out, f"WcHost{name}CudnnMs", fixed(h["cudnn"], 3))
        put(out, f"WcHost{name}ChargedRatio", fixed(h["ratio"], 2))


def _generality(out):
    """The released conv9 kernel with one parameter changed at a time."""
    probes = re.findall(r"^(\d+(?: \d+){6})\s+(OK|ZERO)\s+nonzero (\d+)/(\d+)$",
                        block(MEAS / "generality_audit.log"), re.M)
    base = probes[0][0]
    assert base == f"{B} {C} {H} {W} {CO} {K} 1"

    def groups(shape):
        """Batch, channels (in and out), extent (H and W), kernel and stride."""
        b, c, h, w, co, k, st = shape.split()
        return b, (c, co), (h, w), (k, st)

    failures = 0
    for shape, flag, nonzero, total in probes:
        b, (c, co), (h, w), (k, st) = groups(shape)
        oh = (int(h) - int(k)) // int(st) + 1
        assert int(total) == int(b) * int(co) * oh * oh
        assert flag == ("OK" if int(nonzero) > 0 else "ZERO")
        if shape != base:
            assert sum(x != y for x, y in zip(groups(shape), groups(base))) == 1
            failures += int(nonzero) < int(total)
    put(out, "WcAuditVariations", len(probes) - 1)
    put(out, "WcAuditFailures", failures)


def _generic(out):
    """Shape-generic windowed convolution against cuDNN on nnU-Net's encoder
    shapes, ratio of cuDNN time to windowed time."""
    # Each row's ratio is checked against the two throughputs printed with
    # it, and each printed geometric mean against its rows. Materialization
    # is minimal ('k', one axis unfolded) or double ('k2', two axes).
    rows = []   # ((dimension, materialization, layer), ratio interval)
    log = block(MEAS / "dimscale_2d_vs_3d.log")
    part2d, part3d = log.split("nnU-Net 3D layers")
    for text, dim, mat in ((part2d, "2D", "k"), (part3d, "3D", "k2")):
        sel = [((dim, mat, cin, cout, sp), meet(iv(r), over(iv(tw), iv(tc))))
               for cin, cout, sp, tc, tw, r in re.findall(
                   r"^\s*(\d+)->(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)x\s+\d+$", text, re.M)]
        mean = meet(iv(one(rf"{dim} geometric mean ratio: (\S+)x", text)), geo([r for _, r in sel]))
        if dim == "2D":
            minimal_2d = mean
        rows += sel
    log = block(MEAS / "dimscale_materialization.log")
    sel = {"k2": [], "k": []}
    for cin, cout, sp, tc, t2, t1, r2, r1 in re.findall(
            r"^\s*(\d+)->(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)x\s+(\S+)x$", log, re.M):
        sel["k2"].append((("3D", "k2", cin, cout, sp), meet(iv(r2), over(iv(t2), iv(tc)))))
        sel["k"].append((("3D", "k", cin, cout, sp), meet(iv(r1), over(iv(t1), iv(tc)))))
    minimal_3d = meet(iv(one(r"k\s+materialization[^:]*: (\S+)x", log)), geo([r for _, r in sel["k"]]))
    meet(iv(one(r"k\^2 materialization[^:]*: (\S+)x", log)), geo([r for _, r in sel["k2"]]))
    rows += sel["k2"] + sel["k"]
    minimal_2d = meet(minimal_2d, iv(one(r"2D geomean \(measured previously\)\s*: (\S+)x", log)))
    put(out, "WcGenericSlowdownThreeD", fixed(over(exact(1), minimal_3d), 1))
    put(out, "WcGenericSlowdownTwoD", fixed(over(exact(1), minimal_2d), 1))
    # A configuration wins if any of its measurements does; none may straddle 1.
    assert all(r[1] < 1 or r[0] > 1 for _, r in rows)
    put(out, "WcGenericWins", len({key for key, r in rows if r[0] > 1}))
    put(out, "WcGenericConfigs", len({key for key, _ in rows}))
    layers = lambda dim, mat: len({key for key, _ in rows if key[:2] == (dim, mat)})
    assert layers("2D", "k") + layers("3D", "k2") + layers("3D", "k") == len({key for key, _ in rows})
    put(out, "WcGenericThreeDLayers", layers("3D", "k2"))
    put(out, "WcGenericThreeDBoth", layers("3D", "k"))
    put(out, "WcGenericTwoDLayers", layers("2D", "k"))


def _crossover(out):
    """The RTX 3090 crossover grid."""
    rows = crossover_map()
    dense = [r for r in rows if r.get("mode", "dense") == "dense"]
    depth = [r for r in rows if r.get("mode") == "depthwise"]
    wins = lambda sel: sum(r["ratio"] > 1 for r in sel)
    k3 = [r for r in dense if r["k"] == 3]
    wide = [r for r in dense if r["C"] >= 240 and r["k"] >= 5]
    put(out, "WcGridConfigs", len(dense))
    put(out, "WcGridDenseWins", wins(dense))
    put(out, "WcGridDepthwiseWins", wins(depth))
    ada = [r for r in load("crossover_map_rtx4090.json") if r.get("mode") == "depthwise"]
    printed = one(r"^depthwise: windowed wins in (\d+)/(\d+) configurations$",
                  (LOGS / "cross4090.log").read_text())
    assert (wins(ada), len(ada)) == tuple(map(int, printed)), printed
    assert {(r["C"], r["sp"], r["k"]) for r in ada} == {(r["C"], r["sp"], r["k"]) for r in depth}
    put(out, "WcGridDepthwiseWinsAda", wins(ada))
    put(out, "WcGridKThreeWins", wins(k3))
    put(out, "WcGridKThreeConfigs", len(k3))
    put(out, "WcGridWideWins", wins(wide))
    put(out, "WcGridWideConfigs", len(wide))
    put(out, "WcGridWideBestRatio", fixed(exact(max(r["ratio"] for r in wide)), 2))


def _devices(out):
    """RTX 3090 against RTX 4090 on the dense grid. Each GPU's forward
    convolutions were timed in two sessions (the crossover sweep and the
    forward pass of the training sweep); a configuration is settled on a GPU
    when both sessions pick the same winner."""
    def settled(tag):
        cm = {(r["C"], r["sp"], r["k"]): r["ratio"] for r in load(f"crossover_map_{tag}.json")
              if r.get("mode", "dense") == "dense"}
        tc = {(r["C"], r["sp"], r["k"]): r["fwd_ratio"] for r in load(f"training_crossover_{tag}.json")}
        return {k: cm[k] > 1 for k in cm.keys() & tc.keys() if (cm[k] > 1) == (tc[k] > 1)}
    a, b = settled("rtx3090"), settled("rtx4090")
    both = a.keys() & b.keys()
    put(out, "WcDeviceSettled", len(both))
    put(out, "WcDeviceWinnerChanges", sum(a[k] != b[k] for k in both))


def _network(out):
    """Windowed convolution substituted into the nnU-Net 3D U-Net."""
    log = block(MEAS / "end_to_end_substitution.log")
    rel = one(r"rel_err (\S+)\s+OK", log)
    cud_ms, cud_gb = one(r"^cuDNN\s*:\s*(\S+) ms/patch\s+peak\s+(\S+) GB", log)
    win_ms, win_gb = one(r"^windowed:\s*(\S+) ms/patch\s+peak\s+(\S+) GB", log)
    printed = iv(one(r"END-TO-END ratio \(cuDNN/windowed\): (\S+)x", log))
    slowdown = meet(over(iv(win_ms), iv(cud_ms)), over(exact(1), printed))
    put(out, "WcNetSlowdown", fixed(slowdown, 2))
    put(out, "WcNetMemoryRatio", fixed(over(iv(win_gb), iv(cud_gb)), 1))
    put(out, "WcNetMaxRelErr", latex_sci(rel))


def _dice(out):
    """Dice with cuDNN and with the windowed path, identical weights."""
    rows = load("dice_identical_weights.json")
    log = block(MEAS / "dice_identical_weights_27_cases.log")
    assert len(rows) == int(one(r"^cases: (\d+)$", log))
    printed = dict(zip(("liver", "tumor"), one(r"liver max\|d\| (\S+)\s+tumor max\|d\| (\S+)", log)))
    put(out, "WcDiceCases", len(rows))
    for cls, name in (("liver", "Liver"), ("tumor", "Tumour")):
        pairs = [(r[f"cudnn_{cls}"], r[f"win_{cls}"]) for r in rows]
        assert all(math.isnan(x) == math.isnan(y) for x, y in pairs)
        biggest = max(abs(y - x) for x, y in pairs if not math.isnan(x))
        assert f"{biggest:.2e}" == printed[cls]
        bound = sig(biggest, 2, up=True)
        assert float(bound) >= biggest
        put(out, f"WcDice{name}MaxDiff", latex_sci(sig(biggest, 2)))
        put(out, f"WcDice{name}DiffBound", latex_sci(bound))
    # Lowest share of voxels on which the two segmentations agree, in percent,
    # rounded down so the text is a valid lower bound.
    agree = min(r["voxel_agreement"] for r in rows)
    floor = math.floor(agree * 100 * 1e4) / 1e4
    assert floor <= agree * 100
    put(out, "WcDiceVoxelAgreeMin", f"{floor:.4f}")


def _profile(out):
    """nnU-Net 3D U-Net: FLOP share of convolution and GPU-time shares."""
    share = one(r"^base=30: .* conv share (\S+)%", block(MEAS / "nnunet_flops_conv_share.log"))
    put(out, "WcConvFlopShare", fixed(iv(share), 1))
    shares = {name: iv(v) for v, name in re.findall(
        r"^\s*(\S+)%\s+(CONV|NORM|LAYOUT|OTHER)$",
        block(MEAS / "mednext_conv1_and_nnunet_profile.log"), re.M)}
    assert len(shares) == 4
    meet(exact(100), (sum(x[0] for x in shares.values()), sum(x[1] for x in shares.values())))
    put(out, "WcGpuShareConv", fixed(shares["CONV"], 1))
    put(out, "WcGpuShareNorm", fixed(shares["NORM"], 1))
    put(out, "WcGpuShareLayout", fixed(shares["LAYOUT"], 1))


def _dispatch(out):
    """The shape rule as a dispatcher: its gap to a per-shape oracle on the
    RTX 3090 derivation grid and on the held-out grids of both GPUs, and its
    speed on whole networks against cuDNN and a measurement-based autotuner."""
    def rule(r):
        """prefer_windowed in src/dispatch.py, restated; the held-out runs
        recorded its decisions, which must match."""
        if r["k"] <= 3:
            return False
        if r["C"] >= 240 and r["k"] >= 5:
            return True
        return r["k"] >= 9

    def gap(rows, pick):
        """Geometric mean of the policy's time over the faster algorithm's."""
        return math.exp(sum(math.log((r["win_ms"] if pick(r) else r["cudnn_ms"])
                                     / min(r["cudnn_ms"], r["win_ms"])) for r in rows) / len(rows))

    policies = {"Cudnn": lambda r: False, "Windowed": lambda r: True, "Rule": rule}
    grid = [r for r in crossover_map() if r.get("mode", "dense") == "dense"]
    for name, pick in policies.items():
        put(out, f"WcGapGrid{name}", fixed(exact(gap(grid, pick)), 3))

    # Held-out grids: each row is checked against the table its run printed,
    # each gap against the policy line, and the margin against its own line.
    shapes = None
    for tag, gpu, logname in (("rtx3090", "Ampere", "dispatch.log"), ("rtx4090", "Ada", "disp4090.log")):
        rows = load(f"dispatch_heldout_{tag}.json")
        log = (LOGS / logname).read_text()
        printed = {(int(c), int(s), int(k)): rest for c, s, k, *rest in re.findall(
            r"^\s+(\d+)\s+(\d+)\s+(\d+)\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+(True|False)\s+(True|False)$",
            log, re.M)}
        keys = {(r["C"], r["sp"], r["k"]) for r in rows}
        assert len(rows) == len(keys) == len(printed) and keys == set(printed)
        assert shapes is None or keys == shapes, "the two GPUs' held-out grids differ"
        shapes = keys
        for r in rows:
            assert r["rule_says_windowed"] == rule(r)
            assert r["windowed_actually_faster"] == (r["win_ms"] < r["cudnn_ms"])
            assert printed[r["C"], r["sp"], r["k"]] == [
                f"{r['cudnn_ms']:.2f}", f"{r['win_ms']:.2f}", f"{r['ratio']:.2f}",
                str(r["rule_says_windowed"]), str(r["rule_says_windowed"] == r["windowed_actually_faster"])]
        n, wins = map(int, one(r"^held-out shapes: (\d+), windowed actually faster in (\d+)$", log))
        assert (n, wins) == (len(rows), sum(r["windowed_actually_faster"] for r in rows))
        gaps = {name: meet(exact(gap(rows, pick)), iv(one(
                    rf"^  {name.lower()}\s+total\s+\S+ ms\s+oracle-gap \S+x\s+geo-gap (\S+)x$", log)))
                for name, pick in policies.items()}
        margin = meet(over(gaps["Cudnn"], gaps["Rule"]),
                      iv(one(r"^rule vs always-cuDNN:\s+(\S+)x better$", log)))
        put(out, f"WcHeldMargin{gpu}", fixed((100 * (margin[0] - 1), 100 * (margin[1] - 1)), 2))
        if gpu == "Ampere":
            for name in policies:
                put(out, f"WcGapHeld{name}", fixed(gaps[name], 3))
        else:
            put(out, "WcHeldAdaWindowedWins", wins)
    put(out, "WcHeldShapes", len(shapes))

    # Whole networks: nnU-Net 3D at kernel sizes 3 to 9 under each policy.
    # Each speedup over cuDNN is printed, follows from the printed times, and
    # is restated in the run's verdict block.
    text = "".join((LOGS / f).read_text() for f in ("netdispatch.log", "netdispatch79.log"))
    parts = re.split(r"^nnU-Net 3D, kernel size (\d+), patch \d+\^3$", text, flags=re.M)
    nets = {int(k): body for k, body in zip(parts[1::2], parts[2::2])}
    assert sorted(nets) == [3, 5, 7, 9]
    names = {3: "KThree", 5: "KFive", 7: "KSeven", 9: "KNine"}
    eligible = set()
    selected = []  # the rule's and the autotuner's speeds at every k
    for k, body in nets.items():
        runs = {p: rest for p, *rest in re.findall(
            r"^  (cudnn|windowed|rule|autotune)\s+(\S+) ms\s+peak\s+\S+ GB\s+"
            r"windowed on\s+(\d+)/(\d+) eligible layers\s+rel_err (\S+)$", body, re.M)}
        assert len(runs) == 4 and int(runs["cudnn"][1]) == 0
        eligible |= {int(r[2]) for r in runs.values()}
        rule_v, win_v, tune_v = one(
            rf"^  k={k}: bar \d, [^.]*\. rule is (\S+)x of cuDNN -> \w+\n"
            r"\s+always-windowed would have been (\S+)x, autotune (\S+)x$", text)
        speed = {p: meet(iv(one(rf"^    {p}\s+(\S+)x$", body)), iv(v),
                         over(iv(runs["cudnn"][0]), iv(runs[p][0])))
                 for p, v in (("windowed", win_v), ("rule", rule_v), ("autotune", tune_v))}
        put(out, f"WcDispatchRule{names[k]}", fixed(speed["rule"], 3))
        put(out, f"WcDispatchTune{names[k]}", fixed(speed["autotune"], 3))
        selected += [speed["rule"], speed["autotune"]]
        if k in (3, 5):  # the text: the autotuner is slower than cuDNN here
            assert speed["autotune"][1] < 1, (k, speed["autotune"])
        if k in (3, 9):
            put(out, f"WcDispatchRuleLayers{names[k]}", int(runs["rule"][1]))
        if k == 3:
            # The rule sends no layer to the windowed path here, so it runs the
            # same convolutions as the cuDNN policy, with identical output; the
            # gap between their speeds is the run-to-run difference.
            assert int(runs["rule"][1]) == 0 and float(runs["rule"][3]) == 0
            put(out, "WcDispatchIdenticalGap",
                 fixed((100 * (1 - speed["rule"][1]), 100 * (1 - speed["rule"][0])), 1))
    put(out, "WcDispatchBest", fixed(highest(selected), 3))
    assert len(eligible) == 1
    # The substitution run of the same kernel 3 network counts the same layers.
    sub = one(r"substituted \d+ Conv3d layers, (\d+) actually use the windowed path",
              block(MEAS / "end_to_end_substitution.log"))
    assert eligible == {int(sub)}
    put(out, "WcDispatchEligible", eligible.pop())


def windowed_convolution(out):
    """The price of 3D convolution under windowed convolution (Section IV-A)."""
    for section in (_kernel_level, _accounting, _generality, _generic,
                    _crossover, _devices, _network, _dice, _profile, _dispatch):
        section(out)


# ------------------------------------------------------- kernel placement

# Values the paper cites from other papers, copied from the tables and text
# named below. They are not results of this project.
CITED = {
    # MedNeXt (Roy et al., MICCAI 2023), Table 1, MedNeXt-B ablations, DSC.
    "btcv_k3": "84.01", "btcv_upkern": "84.23", "btcv_twice": "84.00",
    "amos_k3": "89.14", "amos_upkern": "89.38", "amos_twice": "89.18",
    # Im2win on Tensor Cores (Fu et al., IJCNN 2026): overall TFLOPS over cuDNN.
    "im2win_overall": "1.4",
    # Im2win on GPU (Lu et al., Euro-Par 2023): best per-layer TFLOPS over the
    # best cuDNN algorithm.
    "im2win_gpu_best": "1.8",
}
# Placements as the cost benchmark names them, and their macro suffixes.
PLACE = {"3-3-3-3": "Kthree", "3-3-5-5": "Mid", "3-5-5-7": "Deep", "5-5-5-5": "Uni",
         "5-5-3-3": "MirFive", "7-5-5-3": "MirSeven"}
# Marks a value whose measurement has not been made yet; check_paper.py
# refuses a final build that still contains it.
PENDING = r"\pending{}"


def study():
    return json.loads((RESULTS / "training_study.json").read_text())


def cited(out):
    design = study()["design"]
    gain_btcv = (float(CITED["btcv_upkern"]) - float(CITED["btcv_k3"])) / 100
    gain_amos = (float(CITED["amos_upkern"]) - float(CITED["amos_k3"])) / 100
    effect = math.floor((gain_btcv + gain_amos) / 2 * 1000) / 1000  # mean, rounded down
    assert math.isclose(effect, design["design_effect"]), (effect, design)
    assert math.isclose(design["margin"], effect / 2), design
    put(out, "DesignEffect", f"{effect:.3f}")
    put(out, "Margin", f"{design['margin']:.3f}")
    put(out, "DesignEffectBtcv", f"{gain_btcv:.4f}")
    put(out, "DesignEffectAmos", f"{gain_amos:.4f}")
    twice_btcv = (float(CITED["btcv_upkern"]) - float(CITED["btcv_twice"])) / 100
    twice_amos = (float(CITED["amos_upkern"]) - float(CITED["amos_twice"])) / 100
    assert math.floor((twice_btcv + twice_amos) / 2 * 1000) / 1000 == effect  # "the same value"
    put(out, "DesignEffectTwiceBtcv", f"{twice_btcv:.4f}")
    put(out, "DesignEffectTwiceAmos", f"{twice_amos:.4f}")
    put(out, "CitedBtcvKthree", CITED["btcv_k3"])
    put(out, "CitedBtcvUpkern", CITED["btcv_upkern"])
    put(out, "CitedBtcvTwice", CITED["btcv_twice"])
    put(out, "CitedAmosKthree", CITED["amos_k3"])
    put(out, "CitedAmosUpkern", CITED["amos_upkern"])
    put(out, "CitedAmosTwice", CITED["amos_twice"])
    put(out, "WcPaperClaimRatio", CITED["im2win_overall"])
    put(out, "WcGpuPaperBestRatio", CITED["im2win_gpu_best"])


def dataset(out):
    """Volume count from the preprocessing record; validation cases from the
    summaries, which must all score the same cases."""
    text = (MEAS / "nnunet_preprocessed_131_volumes.log").read_text()
    put(out, "TrainVolumes", one(r"2D npz files: (\d+)", text))
    cases = None
    for f in sorted((RESULTS / "validation").glob("*_summary.json")):
        rows = json.loads(f.read_text())["results"]["all"]
        these = {Path(r["reference"]).name: r["2"]["Total Positives Reference"] > 0
                 for r in rows}
        assert cases is None or these == cases, f"{f.name} scores different cases"
        cases = these
    put(out, "ValCases", len(cases))
    put(out, "ValCasesTumour", sum(cases.values()))


def cost_rows():
    """{placement: [row per benchmark invocation]} from the repeated runs."""
    rows = {}
    for f in sorted(RESULTS.glob("receptive_field_cost_repeat_r*.json")):
        for r in json.loads(f.read_text()):
            rows.setdefault(r["placement"], []).append(r)
    return rows


def t_sf(t, df):
    """Student's t survival function; closed form, defined here for df = 2 only."""
    assert df == 2, df
    return 0.5 * (1 - t / math.sqrt(t * t + 2))


def _mean_sd(xs):
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def cost_stats():
    """Per placement: the repeated rows, and mean and SD of training step time,
    training peak memory and patch inference time, checked against the
    analysis JSON."""
    rows = cost_rows()
    assert set(rows) == set(PLACE), sorted(rows)
    n = {len(v) for v in rows.values()}
    assert len(n) == 1, n
    n = n.pop()
    gpus = {r["gpu"] for v in rows.values() for r in v}
    assert gpus == {"NVIDIA GeForce RTX 4090"}, gpus
    ref = study()["cost_repeats"]["repeat"]["placements"]
    stats = {}
    for p, rs in rows.items():
        for key in ("params_m", "gflops", "receptive_field_voxels"):
            assert len({r[key] for r in rs}) == 1, (p, key)
        st = {k: _mean_sd([r[k] for r in rs]) for k in ("train_ms", "train_gb", "infer_ms")}
        for k, (m, sd) in st.items():  # the analysis JSON must agree
            assert math.isclose(m, ref[p][k]["mean"]) and math.isclose(sd, ref[p][k]["sd"]), (p, k)
        stats[p] = st
    return rows, stats, n


def flops():
    """{placement: row} of parameters and FLOPs counted from layer shapes
    (bench_receptive_field.py --count-only), for the same network, patch and
    batch as the timed runs."""
    rows = {r["placement"]: r for r in load("placement_flops.json")}
    timed = cost_rows()
    assert set(rows) == set(timed), sorted(rows)
    for p, r in rows.items():
        t = timed[p][0]
        assert (r["patch"], r["batch"], r["kernels"]) == (t["patch"], t["batch"], t["kernels"]), p
        assert math.isclose(r["params_m"], t["params_m"]), p
        assert r["layers_retuned"] == t["layers_retuned"], p
    return rows


def cost(out):
    rows, stats, n = cost_stats()
    fl = flops()
    put(out, "CostInvocations", n)
    for p, rs in rows.items():
        s, r = PLACE[p], rs[0]
        st = stats[p]
        put(out, f"CostParams{s}", f"{r['params_m']:.2f}")
        put(out, f"CostGflops{s}", f"{fl[p]['gflops']:.1f}")
        put(out, f"CostStep{s}", f"{st['train_ms'][0]:.1f}")
        put(out, f"CostStepSd{s}", f"{st['train_ms'][1]:.1f}")
        put(out, f"CostMem{s}", f"{st['train_gb'][0]:.2f}")
        put(out, f"CostInfer{s}", f"{st['infer_ms'][0]:.1f}")
        put(out, f"CostInferSd{s}", f"{st['infer_ms'][1]:.1f}")
        put(out, f"Rf{s}", r["receptive_field_voxels"])
        if p != "3-3-3-3":
            put(out, f"CostFlopRatio{s}", f"{fl[p]['gflops'] / fl['3-3-3-3']['gflops']:.2f}")
            put(out, f"CostStepRatio{s}", f"{st['train_ms'][0] / stats['3-3-3-3']['train_ms'][0]:.2f}")
            put(out, f"CostInferRatio{s}", f"{st['infer_ms'][0] / stats['3-3-3-3']['infer_ms'][0]:.2f}")
    # The text says every step-time and patch-inference difference exceeds
    # twice the larger SD of the pair.
    for k in ("train_ms", "infer_ms"):
        for a in rows:
            for b in rows:
                if a < b:
                    (ma, sa), (mb, sb) = stats[a][k], stats[b][k]
                    assert abs(ma - mb) > 2 * max(sa, sb), (k, a, b)
    step = {p: stats[p]["train_ms"][0] / stats["3-3-3-3"]["train_ms"][0] for p in rows}
    put(out, "CostExtraShareDeepUni", f"{(step['3-5-5-7'] - 1) / (step['5-5-5-5'] - 1):.2f}")
    # Kernel 5 in the two shallowest levels alone (5-5-3-3), as a share of
    # kernel 5 everywhere.
    put(out, "CostExtraShareMirFiveUni",
        f"{100 * (step['5-5-3-3'] - 1) / (step['5-5-5-5'] - 1):.0f}")
    mem = [stats[p]["train_gb"][0] for p in rows]
    put(out, "CostMemSpreadMb", f"{(max(mem) - min(mem)) * 1000:.1f}")


def reach_rows(name):
    f = RESULTS / f"effective_receptive_field_real_{name}.json"
    return json.loads(f.read_text()) if f.exists() else []


def reach_stats():
    """90% gradient-mass extent on the same real CT patches, initialized and
    trained. A trained arm's per-patch value is its mean over the arm's
    chains; its mean and SD are over patches, as for an initialized network.
    The trained row of 3-3-3-3 is the continued arm, which trains as long as
    the UpKern arms."""
    init = {r["placement"]: r for r in reach_rows("initialized")}
    trained = {r["network"]: r for name in ("trained_chain1", "trained_chains23")
               for r in reach_rows(name)}
    cases = {tuple(p["case"] for p in r["patches"]) for r in [*init.values(), *trained.values()]}
    assert len(cases) == 1, "reach rows measured on different patches"
    assert set(init) == set(PLACE) and all(r["patch"] == 128 for r in init.values())
    n_patches = len(cases.pop())
    chains = study()["design"]["chains"]
    arms = {"3-3-3-3": [c["continued"] for c in chains.values()],
            "3-3-5-5": ["nnUNetTrainerV2_MedNeXt_B_place_3_3_5_5_150ep"],
            "3-5-5-7": [c["3-5-5-7"] for c in chains.values()],
            "5-5-5-5": [c["5-5-5-5"] for c in chains.values()],
            "base": [c["base"] for c in chains.values()]}
    stats = {}
    for arm, nets in arms.items():
        if all(n in trained for n in nets):
            per_patch = [sum(trained[n]["patches"][i]["mass90"] for n in nets) / len(nets)
                         for i in range(len(trained[nets[0]]["patches"]))]
            stats[arm] = _mean_sd(per_patch)
    return init, stats, arms, n_patches


def reach(out):
    init, stats, arms, n_patches = reach_stats()
    put(out, "ReachPatches", n_patches)
    for p, name in PLACE.items():
        m, sd = init[p]["mass90"]["mean"], init[p]["mass90"]["sd"]
        put(out, f"ReachInit{name}", f"{m:.1f}")
        put(out, f"ReachInitSd{name}", f"{sd:.1f}")
        if p in arms:
            t = f"{stats[p][0]:.1f}" if p in stats else PENDING
            put(out, f"ReachTrained{name}", t)
            put(out, f"ReachTrainedSd{name}", f"{stats[p][1]:.1f}" if p in stats else PENDING)
            put(out, f"ReachRow{name}", f"{m:.1f} / {t}")
        else:
            put(out, f"ReachRow{name}", f"{m:.1f}")
    put(out, "ReachTrainedBase", f"{stats['base'][0]:.1f}" if "base" in stats else PENDING)
    if "5-5-5-5" in stats and "3-3-3-3" in stats:
        assert stats["5-5-5-5"][0] < stats["3-3-3-3"][0]  # the text: 5-5-5-5 sits just below
    # The text's claims about initialized reach: 3-5-5-7 reaches further than
    # 5-5-5-5 by more than twice the larger SD (the cost rule's "more"), and
    # each mirrored control is within one SD of kernel 3.
    mi = {p: (r["mass90"]["mean"], r["mass90"]["sd"]) for p, r in init.items()}
    assert mi["3-5-5-7"][0] - mi["5-5-5-5"][0] > 2 * max(mi["3-5-5-7"][1], mi["5-5-5-5"][1])
    for p in ("5-5-3-3", "7-5-5-3"):
        assert abs(mi[p][0] - mi["3-3-3-3"][0]) < min(mi[p][1], mi["3-3-3-3"][1]), p
    # Ordering rule: a pair is reordered only if its trained means are in the
    # opposite order from its means at random initialization and differ by
    # more than the larger trained SD of the pair.
    placed = [p for p in arms if p in PLACE]
    if all(p in stats for p in placed):
        swaps = [(a, b) for a in placed for b in placed
                 if init[a]["mass90"]["mean"] > init[b]["mass90"]["mean"]
                 and stats[b][0] - stats[a][0] > max(stats[a][1], stats[b][1])]
        put(out, "ReachReordered", len(swaps))
        assert not swaps  # the text: no pair changes order by more than the spread
        r1 = lambda x: round(x, 1)
        # Within each chain: trained reach of an UpKern arm minus continued
        # kernel 3's (each network's mean over the same patches).
        trained = {r["network"]: r for name in ("trained_chain1", "trained_chains23")
                   for r in reach_rows(name)}
        net = lambda n: sum(q["mass90"] for q in trained[n]["patches"]) / len(trained[n]["patches"])
        chains = study()["design"]["chains"].values()
        for p, name in (("3-5-5-7", "Deep"), ("5-5-5-5", "Uni")):
            lead = [net(c[p]) - net(c["continued"]) for c in chains]
            # Leads are multiples of 0.05, so halves occur; round them away
            # from zero explicitly rather than through float error.
            half_up = lambda x: math.copysign(math.floor(abs(x) * 10 + 0.5 + 1e-9), x) / 10
            put(out, f"ReachLead{name}Low", signed(half_up(min(lead)), 1))
            put(out, f"ReachLead{name}High", signed(half_up(max(lead)), 1))
            if p == "3-5-5-7":
                put(out, "ReachLeadDeepMean", f"{sum(lead) / len(lead):.1f}")
                assert min(lead) > 0  # the text: further in every chain
            else:
                assert min(lead) < 0 < max(lead)  # the text: changes sign between chains
            m, sd = _mean_sd(lead)
            tval = m / (sd / math.sqrt(len(lead)))
            put(out, f"ReachLead{name}T", f"{tval:.1f}")
            put(out, f"ReachLead{name}P", f"{2 * t_sf(abs(tval), len(lead) - 1):.2f}")
        # "within one SD of each other": the largest gap between trained
        # placements is below the smallest SD over patches.
        means = [r1(stats[p][0]) for p in placed]
        spread = max(means) - min(means)
        assert spread < min(stats[p][1] for p in placed), spread
        put(out, "ReachTrainedSpread", f"{spread:.1f}")
    else:
        put(out, "ReachReordered", PENDING)


def pilot(out):
    """The seed pair: two kernel 3 runs that differ only in random state."""
    d = json.loads((RESULTS / "variance_pilot.json").read_text())
    assert d["n_runs"] == 2, d["n_runs"]
    liver, = d["classes"]["1"]["pairs"]
    tumour, = d["classes"]["2"]["pairs"]
    assert liver["dropped"] == 0 and liver["n"] == 27, liver
    put(out, "PilotLiverSpread", f"{liver['spread']:.4f}")
    # The pilot averaged tumour over the cases scored in both runs, which adds
    # tumour-free cases where both runs scored 0. The paper averages tumour over
    # the cases that contain tumour, so the spread is taken on that rule from
    # the training study, which converts it exactly (pilot_spread). The test is
    # the same either way: a difference of zero does not enter the signed-rank
    # test.
    with_tumour = sum(r["2"]["Total Positives Reference"] > 0 for r in json.loads(
        (RESULTS / "validation" / "nnUNetTrainerV2_MedNeXt_B_k3_150ep_s1_summary.json")
        .read_text())["results"]["all"])
    spread = study()["pilot_spread"]["tumor"]
    assert math.isclose(spread, tumour["spread"] * tumour["n"] / with_tumour), spread
    put(out, "PilotTumourSpread", f"{spread:.3f}")
    put(out, "PilotTumourCases", with_tumour)
    assert tumour["p"] < 0.05  # the text says the test calls the runs different
    put(out, "PilotTumourP", f"{tumour['p']:.3f}")


# Arms of a chain and the macro names of arms and chains.
ARMS = {"base": "Base", "continued": "Cont", "3-5-5-7": "Deep", "5-5-5-5": "Uni"}
CHAIN_NAMES = {"1": "One", "2": "Two", "3": "Three"}
SINGLES = {"nnUNetTrainerV2_MedNeXt_B_place_3_3_5_5_150ep": "MidOne",
           "nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_scratch_150ep": "ScratchOne",
           "nnUNetTrainerV2_150ep": "Nnunet"}


def signed(x, digits=5):
    """A difference with its sign; one that rounds to zero prints unsigned.
    Liver contrasts range from about 1e-6 to 1e-3 in magnitude, so they print at five decimals,
    the resolution of the per-run means they are taken from."""
    text = f"{x:+.{digits}f}"
    return rf"\ensuremath{{{text if float(text) != 0 else f'{0:.{digits}f}'}}}"


def summary_means(trainer):
    """Mean liver Dice over all cases and mean tumour Dice over the cases with
    tumour, recomputed from the run's validation summary."""
    rows = json.loads((RESULTS / "validation" / f"{trainer}_summary.json")
                      .read_text())["results"]["all"]
    liver = [r["1"]["Dice"] for r in rows if r["1"]["Total Positives Reference"] > 0]
    tumour = [r["2"]["Dice"] for r in rows if r["2"]["Total Positives Reference"] > 0]
    return sum(liver) / len(liver), sum(tumour) / len(tumour)


def trained(out):
    """Dice per run, the two test families and the positive control. A value
    is pending until every chain it depends on has completed."""
    d = study()
    runs = {r["trainer"]: r for r in d["rows"]}
    for r in runs.values():  # the analysis must agree with the summaries
        liver, tumour = summary_means(r["trainer"])
        assert math.isclose(liver, r["dice_liver"]) and math.isclose(tumour, r["dice_tumor"]), r["trainer"]
    chains = d["design"]["chains"]
    complete = all(t in runs for c in chains.values() for k, t in c.items() if k in ARMS)

    # Liver Dice at five decimals, so that subtracting two printed means
    # reproduces the printed contrast to the last digit; tumour at four.
    digits = {"dice_liver": 5, "dice_tumor": 4}

    def dice(trainer, key):
        return f"{runs[trainer][key]:.{digits[key]}f}" if trainer in runs else PENDING

    for arm, a in ARMS.items():
        for c, cn in CHAIN_NAMES.items():
            put(out, f"Liver{a}{cn}", dice(chains[c][arm], "dice_liver"))
        for cls, key in (("Liver", "dice_liver"), ("Tumour", "dice_tumor")):
            vals = [runs[chains[c][arm]][key] for c in CHAIN_NAMES if chains[c][arm] in runs]
            m, sd = _mean_sd(vals) if complete else (None, None)
            put(out, f"{cls}{a}Mean", f"{m:.{digits[key]}f}" if complete else PENDING)
            put(out, f"{cls}{a}Sd", f"{sd:.{digits[key]}f}" if complete else PENDING)
    for trainer, name in SINGLES.items():
        put(out, f"Liver{name}", dice(trainer, "dice_liver"))
        put(out, f"Tumour{name}", dice(trainer, "dice_tumor"))

    for fam, arms in (("FamA", ("3-5-5-7", "5-5-5-5")), ("FamB", ("3-5-5-7", "continued"))):
        for arm in arms:
            r, a = d[fam.replace("Fam", "family_").lower()][arm], ARMS[arm]
            for c, cn in CHAIN_NAMES.items():
                v = r["per_chain"].get(c)
                put(out, f"{fam}{a}{cn}", signed(v["liver"]) if v else PENDING)
            ok = complete and r["liver"]["n"] == len(CHAIN_NAMES)
            put(out, f"{fam}{a}Mean", signed(r["liver"]["mean"]) if ok else PENDING)
            put(out, f"{fam}{a}Sd", f"{r['liver']['sd']:.5f}" if ok else PENDING)
            put(out, f"{fam}{a}P", f"{r['p_holm']:.2g}" if ok else PENDING)
            put(out, f"{fam}{a}Tumour", signed(r["tumor"]["mean"], 4) if ok else PENDING)
            late = [r["per_chain"][c]["liver"] for c in ("2", "3") if c in r["per_chain"]]
            put(out, f"{fam}{a}NoOne", signed(sum(late) / 2) if complete and len(late) == 2
                else PENDING)
            if fam == "FamB":
                put(out, f"{fam}{a}Lower", signed(r["lower95_one_sided"]) if ok else PENDING)
                assert not ok or r["lower95_one_sided"] > -d["design"]["margin"]
            if fam == "FamA":
                put(out, f"{fam}{a}Mre", f"{r['minimum_resolvable_effect']:.5f}" if ok else PENDING)
                put(out, f"{fam}{a}Upper", signed(r["upper95_one_sided"]) if ok else PENDING)

    pc = d["positive_control"]
    ok = complete and pc["p"] is not None
    put(out, "PosBaseMean", f"{pc['bases']['mean']:.5f}" if ok else PENDING)
    put(out, "PosBaseSd", f"{pc['bases']['sd']:.5f}" if ok else PENDING)
    put(out, "PosP", f"{pc['p']:.2g}" if ok else PENDING)
    put(out, "PosT", f"{pc['t']:.1f}" if ok else PENDING)

    # Single runs of chain 1, each against its epoch-matched kernel 3 run:
    # scratch 3-5-5-7 (150 epochs) against the base, 3-3-5-5 against continued.
    single = d["single_runs"]
    put(out, "SingleScratchMinusBase", signed(single["3-5-5-7 scratch minus kernel 3 base (chain 1)"]))
    put(out, "SingleMidMinusCont", signed(single["3-3-5-5 minus continued (chain 1)"]))

    # Tumour differences against the control, per UpKern arm over the chains.
    for arm, a in (("3-5-5-7", "Deep"), ("5-5-5-5", "Uni")):
        tum = [v["tumor"] for v in d["family_a"][arm]["per_chain"].values()]
        put(out, f"TumourDiff{a}Low", signed(min(tum), 4) if complete else PENDING)
        put(out, f"TumourDiff{a}High", signed(max(tum), 4) if complete else PENDING)
    if complete:
        # The text: 5-5-5-5 has the highest tumour Dice of the three arms in every chain.
        tr = {r["trainer"]: r["dice_tumor"] for r in d["rows"]}
        for c in chains.values():
            assert tr[c["5-5-5-5"]] > max(tr[c["3-5-5-7"]], tr[c["continued"]]), c
    liv = [abs(v["liver"]) for arm in ("3-5-5-7", "5-5-5-5")
           for v in d["family_a"][arm]["per_chain"].values()]
    put(out, "LiverDiffMax", f"{max(liv):.5f}" if complete else PENDING)

    # Every trained arm against its own chain's base (not a tested contrast):
    # the comparison the control exists to correct.
    if complete:
        rows = {r["trainer"]: r["dice_liver"] for r in d["rows"]}
        chains = d["design"]["chains"].values()
        up = [rows[c[a]] - rows[c["base"]] for c in chains for a in ("3-5-5-7", "5-5-5-5")]
        cont = [rows[c["continued"]] - rows[c["base"]] for c in chains]
        assert min(up) > 0 and min(cont) > 0
    for key, vals in (("UpOverBase", up if complete else None), ("ContOverBase", cont if complete else None)):
        put(out, f"{key}Low", signed(min(vals)) if vals else PENDING)
        put(out, f"{key}High", signed(max(vals)) if vals else PENDING)


# Each test's sentence, from the wording table the analysis applies (fixed
# before the replicate chains ran); the paper prints it as given.
WORDING = {
    "Uniform enlargement improves on kernel 3": "WordUniImproves",
    "3-5-5-7 improves on kernel 3": "WordDeepImproves",
    "Kernel 3 is within 0.001 liver Dice of uniform enlargement": "WordKthreeNearUni",
    "3-5-5-7 retains uniform enlargement's liver accuracy to within 0.001 liver Dice":
        "WordDeepRetains",
    "A gain as large as the design effect (0.002) is excluded for 3-5-5-7": "WordExcludeDeep",
    "A gain as large as the design effect (0.002) is excluded for 5-5-5-5": "WordExcludeUni",
    "MedNeXt kernel 3 and nnU-Net differ (positive control)": "WordPositive",
}
FIXED_ROWS = {"3-3-5-5", "Training strategy (UpKern against scratch at equal budget)"}


def upkern_pair(out):
    """The two UpKern arms of a chain share a base and differ only in where the
    large kernels sit. Their mean liver Dice can coincide to 1e-5, so the text
    shows that the runs differ case by case: the largest per-case difference in
    liver Dice, and (asserted) that no case scores identically."""
    d = study()
    chains = d["design"]["chains"]
    runs = {r["trainer"] for r in d["rows"]}
    complete = all(t in runs for c in chains.values() for k, t in c.items() if k in ARMS)
    gaps, sds, identical, zs = [], [], 0, []
    for c in chains.values():
        if c["3-5-5-7"] in runs and c["5-5-5-5"] in runs:
            a, b = case_scores(c["3-5-5-7"]), case_scores(c["5-5-5-5"])
            assert a.keys() == b.keys()
            diffs = [a[k]["1"][0] - b[k]["1"][0] for k in a]
            gaps.append(max(abs(x) for x in diffs))
            m, sd = _mean_sd(diffs)
            sds.append(sd)
            identical += sum(x == 0 for x in diffs)
            # The chain mean's distance from zero in standard errors of the
            # per-case mean difference; under case-level noise alone (normal)
            # P(|Z| <= z) is uniform, so the chains combine by Fisher's method.
            zs.append(abs(m) / (sd / math.sqrt(len(diffs))))
    put(out, "UpkernPairMaxCase", f"{max(gaps):.4f}" if complete else PENDING)
    put(out, "UpkernPairSdLow", f"{min(sds):.4f}" if complete else PENDING)
    put(out, "UpkernPairSdHigh", f"{max(sds):.4f}" if complete else PENDING)
    assert not complete or identical == 0, "the text says no case scores the same in both"
    if complete:
        for z, name in zip(zs, ("One", "Two", "Three")):
            put(out, f"UpkernPairZ{name}", f"{z:.2g}")
        x = math.prod(math.erf(z / math.sqrt(2)) for z in zs)
        # Fisher's method: P(product of k uniforms <= x), here k = 3.
        lx = -math.log(x)
        chance = x * sum(lx ** i / math.factorial(i) for i in range(len(zs)))
        put(out, "UpkernPairChance", latex_sci(f"{chance:.0e}"))
    plan = (PAPER.parent / "analysis_plan.md").read_text()
    lo, hi = re.search(r"chain SD is below about\s+(\S+) \(Holm's first step\) or about\s+(\S+) \(second", plan).groups()
    put(out, "PlanPassSdLow", lo)
    put(out, "PlanPassSdHigh", hi)


def wording(out):
    """The outcome of each tested statement. An interim verdict on fewer than
    all chains is pending, so the table never prints one."""
    d = study()
    runs = {r["trainer"] for r in d["rows"]}
    complete = all(t in runs for c in d["design"]["chains"].values()
                   for k, t in c.items() if k in ARMS)
    rows = {r["statement"]: r["wording"] for r in d["wording"]}
    assert set(rows) == set(WORDING) | FIXED_ROWS, sorted(set(rows) ^ (set(WORDING) | FIXED_ROWS))
    for statement, name in WORDING.items():
        text = rows[statement].replace("α", r"$\alpha$").replace("%", r"\%")
        assert text.isascii(), text
        put(out, name, text if complete else PENDING)


def case_scores(trainer):
    """{case number: {class: (Dice, reference voxels, predicted voxels)}}."""
    rows = json.loads((RESULTS / "validation" / f"{trainer}_summary.json")
                      .read_text())["results"]["all"]
    return {int(re.search(r"liver_(\d+)", r["reference"]).group(1)):
            {c: (r[c]["Dice"], r[c]["Total Positives Reference"], r[c]["Total Positives Test"])
             for c in ("1", "2")} for r in rows}


def failures(out):
    """Per-case failure analysis over every trained run (exploratory). Each
    statement holds over all runs, so it is pending until every run exists."""
    from scipy.stats import spearmanr
    d = study()
    chains = d["design"]["chains"]
    medtrainers = [t for c in chains.values() for k, t in c.items() if k in ARMS]
    medtrainers += [t for t in SINGLES if "MedNeXt" in t]
    have = [t for t in medtrainers if (RESULTS / "validation" / f"{t}_summary.json").exists()]
    complete = len(have) == len(medtrainers)
    runs = {t: case_scores(t) for t in have}
    nnunet = case_scores("nnUNetTrainerV2_150ep")

    def final(value):
        return value if complete else PENDING

    put(out, "FailMednextRuns", final(len(have)))
    # The two lowest liver Dice cases, and how many runs share them.
    worst = {t: tuple(sorted(sorted(r, key=lambda c: r[c]["1"][0])[:2])) for t, r in runs.items()}
    common = max(set(worst.values()), key=list(worst.values()).count)
    put(out, "FailWorstA", final(common[0]))
    put(out, "FailWorstB", final(common[1]))
    put(out, "FailWorstRuns", final(list(worst.values()).count(common)))
    vals = [runs[t][c]["1"][0] for t in have for c in common]
    put(out, "FailWorstLow", final(f"{min(vals):.3f}"))
    put(out, "FailWorstHigh", final(f"{max(vals):.3f}"))
    # False tumour on the tumour-free cases.
    free = sorted(c for c, v in nnunet.items() if v["2"][1] == 0)
    assert all(sorted(c for c, v in r.items() if v["2"][1] == 0) == free for r in runs.values())
    put(out, "FailFreeCases", len(free))
    fp = {c: [r[c]["2"][2] for r in [*runs.values(), nnunet]] for c in free}
    big = max(free, key=lambda c: min(fp[c]))
    put(out, "FailFpCase", final(big))
    put(out, "FailFpLow", final(f"{min(fp[big]):,}".replace(",", "{,}")))
    put(out, "FailFpHigh", final(f"{max(fp[big]):,}".replace(",", "{,}")))
    others = [v for c in free if c != big for v in fp[c]]
    put(out, "FailFpOthersMax", final(max(others)))
    # Tumour Dice against tumour size: each case's mean over the MedNeXt runs.
    tum = sorted(c for c, v in nnunet.items() if v["2"][1] > 0)
    size = [nnunet[c]["2"][1] for c in tum]
    dice = [sum(r[c]["2"][0] for r in runs.values()) / len(runs) for c in tum]
    rho, p = spearmanr(size, dice)
    put(out, "FailRho", final(f"{rho:.2f}"))
    put(out, "FailRhoP", final(f"{p:.2g}"))
    small = [dv for sv, dv in zip(size, dice) if sv < SMALL_TUMOUR]
    put(out, "FailSmallSize", f"{SMALL_TUMOUR:,}".replace(",", "{,}"))
    put(out, "FailSmallCount", final(len(small)))
    put(out, "FailSmallMax", final(f"{max(small):.2f}"))


# Training logs per chain and arm. Chain 1's logs carry their own names;
# chains 2 and 3 use the trainer name.
CURVE_LOGS = {
    1: {"base": "train_k3_s1.log", "continued": "train_place_3_3_3_3_continued.log",
        "3-5-5-7": "train_place_3_5_5_7.log", "5-5-5-5": "train_place_5_5_5_5.log"},
    **{c: {"base": f"nnUNetTrainerV2_MedNeXt_B_k3_150ep_s{sd}_training_log.txt",
           "continued": f"nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep_from_s{sd}_training_log.txt",
           "3-5-5-7": f"nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep_from_s{sd}_training_log.txt",
           "5-5-5-5": f"nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep_from_s{sd}_training_log.txt"}
       for c, sd in ((2, 3), (3, 4))},
}
EPOCH_LINE = re.compile(r"^epoch:\s+(\d+)\s*$")
DICE_LINE = re.compile(r"Average global foreground Dice: \[(.*)\]")


def dice_by_epoch(path):
    """nnU-Net's online (pseudo) Dice per epoch, {epoch: (liver, tumour)}; a
    resumed run repeats epochs after its last save, and the last one is kept."""
    out, epoch = {}, None
    for line in path.read_text().splitlines():
        m = EPOCH_LINE.match(line)
        if m:
            epoch = int(m.group(1))
            continue
        m = DICE_LINE.search(line)
        if m and epoch is not None:
            out[epoch] = tuple(float(v) for v in re.findall(r"(\d+\.\d+)", m.group(1))[:2])
    return out


def complete_chains():
    """Chains whose four training logs are all present."""
    return [c for c, arms in CURVE_LOGS.items() if all((LOGS / f).is_file() for f in arms.values())]


CURVE_MID, CURVE_LATE = range(100, 110), range(140, 150)
CURVE_SMOOTH = 10  # epochs in the figure's moving average
SMALL_TUMOUR = 1000  # voxels; the threshold of an exploratory statement


def curves(out):
    """Whether 150 epochs is near a plateau: the change in mean liver
    pseudo-Dice from epochs 100-109 to 140-149 of every run of every chain."""
    chains = complete_chains()
    done = len(chains) == len(CURVE_LOGS)
    gains = {}
    for arm in ARMS:
        for c in chains:
            d = dice_by_epoch(LOGS / CURVE_LOGS[c][arm])
            assert sorted(d) == list(range(150)), (c, arm)
            late = sum(d[e][0] for e in CURVE_LATE) / len(CURVE_LATE)
            mid = sum(d[e][0] for e in CURVE_MID) / len(CURVE_MID)
            gains.setdefault(arm, []).append(late - mid)
    for arm, name in ARMS.items():
        g = gains.get(arm, [])
        put(out, f"CurveGain{name}", f"{sum(g) / len(g):.4f}" if done else PENDING)
    put(out, "CurveSmooth", CURVE_SMOOTH)
    put(out, "CurveMidEpochs", f"{CURVE_MID[0]} to {CURVE_MID[-1]}")
    put(out, "CurveLateEpochs", f"{CURVE_LATE[0]} to {CURVE_LATE[-1]}")
    rising = sum(v > 0 for g in gains.values() for v in g)
    put(out, "CurveRising", rising if done else PENDING)
    put(out, "CurveRuns", sum(len(g) for g in gains.values()) if done else PENDING)


def volume(out):
    """Whole-volume inference: each run's validation prediction time (the
    final checkpoint save to the end of prediction, 27 volumes with mirroring,
    including export). Chains 2 and 3 ran on two different RTX 4090 hosts, one
    run per arm on each, so the times are the two per-host values and each arm
    is compared with its chain's kernel 3 base on the same host."""
    vol = study()["whole_volume_seconds"]
    chains = study()["design"]["chains"]
    # Each chain's host, read from its base run's host record.
    hosts = {cn: (RESULTS / "validation" / f"{chains[c]['base']}_host.txt").read_text().strip()
             for c, cn in (("2", "Two"), ("3", "Three"))}
    assert len(set(hosts.values())) == 2
    assert all(set(vol[arm]) == set(hosts.values()) and vol[arm][h]["n"] == 1
               for arm in ARMS for h in hosts.values()), vol
    for arm, name in ARMS.items():
        for cn, h in hosts.items():
            put(out, f"VolTime{name}{cn}", f"{vol[arm][h]['mean']:.0f}")
            put(out, f"VolRatio{name}{cn}", f"{vol[arm][h]['mean'] / vol['base'][h]['mean']:.2f}")


def kernel_placement(out):
    cited(out)
    dataset(out)
    pilot(out)
    trained(out)
    upkern_pair(out)
    wording(out)
    failures(out)
    curves(out)
    volume(out)
    cost(out)
    reach(out)


SECTIONS = [windowed_convolution, kernel_placement]


def main():
    out = {}
    for section in SECTIONS:
        section(out)
    lines = ["% Generated by make_numbers.py from the files in results/; do not edit."]
    lines += [rf"\newcommand{{\{name}}}{{{out[name]}}}" for name in sorted(out)]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    for name in sorted(out):
        print(f"{name:<28} {out[name]}")
    print(f"\n{len(out)} macros written to {PAPER / 'numbers.tex'}")


if __name__ == "__main__":
    main()
