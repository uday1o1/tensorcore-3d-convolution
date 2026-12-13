# Convolution Cost in Volumetric Segmentation

**Author:** Uday Arora

## Abstract

Volumetric medical segmentation networks are built on 3D convolution, and its cost limits how far they can grow: MedNeXt notes that the computational requirements of indefinitely scaling kernel sizes in 3D networks quickly become prohibitive. This project asks two questions about that cost: can the convolution itself be made cheaper, and, since largely it cannot, where in a network is it worth spending?

Part I examines windowed convolution (Im2win), a memory-efficient method developed across papers from 2022 to 2026, all two-dimensional, whose most recent version reports 1.4 times cuDNN's overall Tensor Core throughput. On the authors' 3x3 benchmark layer the published timing leaves the window materialization outside the timed loop. On one RTX 3090 host the released kernel reached 37.0 TFLOPS against cuDNN's 23.8 in dedicated timing runs, a ratio of 1.56 that charging for the materialization moves to 1.13, but cuDNN on that host varied between runs from 17.6 to 42.4 TFLOPS. On a second RTX 3090 with the same driver and libraries, cuDNN ran at 41.2 to 41.4 TFLOPS in all 25 fresh processes, the profiled call in each launching the same implicit GEMM kernel, while the released kernel alternated with it reached 36.3 to 36.9: there cuDNN is faster even at the kernel level, the kernel at 0.88 to 0.89 of it within each alternated round, and 0.65 once the materialization is charged. The three released kernels whose launch grids we recorded use hardcoded grid dimensions, and the conv9 kernel, run at eight single-parameter variations of its benchmark shape, returns silently zero or partially computed output at seven of them. A shape-generic windowed convolution for 2D and 3D, verified against cuDNN, is 2.34 times slower on 3.9 times the memory inside a whole 3D segmentation network at kernel size 3, with Dice unchanged to four decimal places (mean voxel agreement 1.000000, lowest case 0.999999, across 27 validation cases on identical trained weights). The outcome is consistent with materialization volume relative to reduction depth setting the cost, and three manipulations agree with that account: dimensionality, materialization strategy and kernel size. Because the two algorithms scale differently in kernel size, their curves cross: over 60 configurations at seven trials each the windowed method wins 26, none of the 12 at kernel size 3 and 11 of 12 at 240 channels with kernel size 5 or above, saving up to 735 ms on a single convolution. A rule reading only layer shape lands within 2.1 percent of a per-shape oracle on that grid and 4.1 percent on held-out shapes, against 13.2 and 16.0 percent (12.6 and 9.8 held out) for the two pure strategies. On whole networks it falls short of cuDNN at kernel size 5 (0.994x) and regresses at kernel size 9 (0.819x), and on a second GPU its advantage over always calling cuDNN on held-out shapes shrinks to 0.01 percent; both are reported rather than tuned away.

Part II takes the cost as close to fixed and asks where to spend it, in MedNeXt with standard operations only. Placing large kernels in the deep stages (3-5-5-7) obtains more receptive field than enlarging every stage (5-5-5-5) at 1.32 against 2.00 times the training step cost, so uniform enlargement is dominated without any accuracy measurement; the deep placements 3-3-5-5 and 3-5-5-7 mirrored into the shallow stages (5-5-3-3, 7-5-5-3) cost 1.80 and 2.91 times kernel 3's step on a second RTX 3090, against 1.07 and 1.28 for the originals there, and add no measured reach, and at the 128-cubed training patch the deep placement costs 1.35 against 2.27. Trained on MSD Liver, every UpKern placement gains about 0.001 liver Dice over kernel 3, but kernel 3 retrained by the same protocol gains 0.0008, and against that control no placement's difference exceeds the seed spread: on this task the larger kernels add no accuracy the design can resolve.

## Repository Contents

- `proposal.md`, `literature-survey.md`, `novelty-feasibility-audit.md`: the
  project proposal with its survey of related work and its novelty and
  feasibility review.
- `src/`: shape-generic windowed convolution for 2D and 3D, FFT convolution, the
  drop-in `nn.Conv3d` replacement, the shape-aware dispatcher, and the per-stage
  kernel placement utilities. See `src/README.md`.
- `bench/`: correctness verification and the benchmarks behind the reported
  numbers; the Part I measurements made with short inline scripts are recorded
  verbatim in `results/logs/measurements/`.
- `results/`: the measured data those benchmarks produced.
- `requirements.txt`: pinned dependency versions; torch 2.11.0 is the version
  every recorded host ran.

## Headline results

The project has two parts. The first asks whether the convolution itself can be
made cheaper. The second takes the answer as given and asks where the
convolution is worth spending.

**Part I, windowed convolution.** Presented in the literature as a faster
alternative to cuDNN, it loses at kernel size 3 in shape-generic form in all
12 grid shapes and 7 of 8 held-out shapes on the RTX 3090 (the eighth at
1.009), and the released hand-tuned kernel's advantage on its 3x3 benchmark
layer holds on one RTX 3090 host and not on another.
On the authors' own 3x3 benchmark layer, one RTX 3090 host gave the released
kernel 1.56x cuDNN in dedicated timing runs (37.0 against 23.8 TFLOPS) and
1.13x once the window materialization is timed, but cuDNN there ranged from
17.6 to 42.4 TFLOPS between runs. A second RTX 3090 host with the same driver
and libraries gives the reverse: cuDNN ran at 41.2 to 41.4 TFLOPS in all 25 fresh
processes with the same implicit GEMM kernel, and the released kernel,
alternated with it on that host, reached 36.3 to 36.9, so cuDNN is faster even
at the kernel level (0.88x to 0.89x within each alternated round) and the
windowed path is 0.65x with the
materialization charged. Substituted into a whole 3D segmentation network the
shape-generic implementation is 2.34x slower on 3.9x the memory, with Dice
unchanged to four decimal places.

The two algorithms do scale differently in kernel size, and the curves cross.
Across a 60-configuration sweep at seven trials each the windowed method wins in
26: never at kernel size 3 on the median in any of the 12 sweep shapes (one
RTX 3090 trial reached 1.15, and 7 of 8 RTX 3090 held-out kernel size 3 shapes also
lose, the eighth at 1.009), and in 11 of 12 at
240 channels with kernel size 5 or above. Neither pure strategy is close to
optimal, so the useful artifact is a dispatcher rather than a replacement. A
rule reading only layer shape lands within 2.1% of a per-shape oracle on the
grid it was read from, against 13.2% and 16.0% for the pure strategies, and
within 4.1% on held-out shapes, against 12.6% and 9.8%.

That rule then fails in two ways worth reporting. On whole networks it does
not beat cuDNN at kernel size 5 (0.994x, where an autotuner reaches 0.908x) and
regresses at kernel size 9 to 0.819x where an autotuner reaches 1.025x. And on a second
GPU, an RTX 4090 host against the RTX 3090 host, 13 of the 54
configurations that two independent sessions on each host agree on change
winner. The clause that looked strongest on the RTX 3090 (240 channels,
kernel size 5 or above, 11 of 12 grid cells) holds in only 8 of 12 grid cells
and 3 of 6 held-out cells on the RTX 4090, and on held-out shapes the rule's
advantage over simply calling cuDNN falls from 8.25% to 0.01%. A second RTX
4090 host (driver 580.95.05, AMD EPYC 7742, 400 W power limit) changes no
winner against the first in the 57 configurations both hosts settle by the same
two-session standard, while each differs from the RTX 3090 host in 13 or 14.
On the RTX 4090 side, then, the change follows the GPU rather than the host.

**Part II, kernel placement.** Given that the cost is close to fixed, the
question is where to spend it, and the usual candidate is receptive field.
Cost is very unevenly distributed across stages: enlarging an early-stage kernel
is expensive because it carries the full spatial extent, while a deep stage has
been downsampled repeatedly and is nearly free to enlarge.

Measured on MedNeXt with standard operations only, uniform enlargement is
dominated on cost and receptive field. Placing large kernels deep (3-5-5-7)
obtains more receptive field than enlarging every stage (5-5-5-5), 371 voxels
against 301 in theory and 73 against 67 by the 90 percent mass extent measured
on one random initialization, at lower training step cost, 1.32x against
2.00x. It is better on both axes at once, which needs no accuracy measurement
to establish. FLOPs rank the two the same way but understate the gap, rating
uniform enlargement at 1.21x where the measured training step is 2.00x. Whole
epochs on one RTX 4090 keep the order at a smaller gap: 5-5-5-5 takes 1.64x and
3-5-5-7 (the from-scratch run) 1.11x the epoch time of kernel 3 (the continued
run), from the median epochs of the RTX 4090 rows in the table below, which
also include data loading and validation. Since the trained comparison below
finds no accuracy difference this design can resolve between the placements
and kernel 3 trained for the same total epochs, kernel 3 is the cheapest of
them on FLOPs, latency and step cost, with peak training memory 2.55 GB for
all four.

Two controls test whether depth, rather than the number of enlarged layers,
sets the price. Mirroring the deep placements into the shallow stages
(5-5-3-3 for 3-3-5-5, 7-5-5-3 for 3-5-5-7) puts the same kernel sizes where the
spatial extent is largest, and enlarges fewer layers (10 and 15 against 12 and
17, since the bottleneck takes the deepest stage's kernel). In a second session on another RTX 3090
(`results/receptive_field_cost_controls.json`,
`results/effective_receptive_field_controls.json`), the mirrors cost 1.80x and
2.91x the kernel 3 step against 1.07x and 1.28x for the deep originals, and
their 90 percent mass extent is 59 voxels, the same as kernel 3, against 70
and 73. At the 128-cubed patch the study trained with
(`results/receptive_field_cost_p128.json`), the order holds and each deep
placement's gap to its mirror and to 5-5-5-5 widens:

| Placement | Step cost, 64-cubed (second session) | Step cost, 128-cubed | 90% mass extent |
|---|---|---|---|
| 3-3-3-3 | 1.00x | 1.00x | 59 |
| 3-3-5-5 | 1.07x | 1.08x | 70 |
| 3-5-5-7 | 1.28x | 1.35x | 73 |
| 5-5-5-5 | 1.87x | 2.27x | 67 |
| 5-5-3-3 | 1.80x | 2.20x | 59 |
| 7-5-5-3 | 2.91x | 3.94x | 59 |

The second session's ratios for the three enlarged study placements (1.07, 1.28, 1.87)
sit below the first's (1.08, 1.32, 2.00) and keep their order; peak training
memory is 2.55 GB at 64-cubed and 20.1 GB at 128-cubed for every placement.

**Trained comparison: no measurable accuracy gain from the larger kernels.**
Each placement was trained for 150 epochs on fold 0 of MSD Liver, under the
same plans and evaluation, and compared with MedNeXt-B at kernel 3. A
difference counts only if it exceeds the seed spread measured by training one
configuration twice (liver 0.0005, tumour 0.0424, the pair's 0.0407 over the
25 cases both runs score re-expressed over the 24 validation cases that
contain tumour); tumour is scored on those 24 cases. Step cost, FLOPs, inference time and
receptive field come from `results/receptive_field_cost.json` and
`results/effective_receptive_field.json` (RTX 3090; cost at a 64-cubed
patch, batch 2, fp16 autocast; the 90 percent mass extent from the input
gradient of the initialized network at a 96-cubed patch); peak training memory there is 2.55 GB for every placement. Epoch time is
the median over the run's 150 epochs on its own training GPU.

| Configuration | Step cost | FLOPs | Inference | Receptive field (theory / 90% mass) | Liver Dice | vs kernel 3 | Tumour Dice | vs kernel 3 | Epoch time |
|---|---|---|---|---|---|---|---|---|---|
| 3-3-3-3 (kernel 3) | 1.00x | 1.00x | 1.00x | 151 / 59 | 0.9642 | | 0.7099 | | 125.5 s, 3090 |
| 3-3-5-5, UpKern | 1.08x | 1.01x | 1.04x | 271 / 70 | 0.9652 | +0.0010 | 0.7311 | +0.0213 | 107.9 s, 4090 |
| 3-5-5-7, UpKern | 1.32x | 1.06x | 1.22x | 371 / 73 | 0.9653 | +0.0011 | 0.7436 | +0.0338 | 172.9 s, 3090 |
| 5-5-5-5, UpKern | 2.00x | 1.21x | 1.43x | 301 / 67 | 0.9653 | +0.0011 | 0.7564 | +0.0465 | 176.4 s, 4090 |
| 3-5-5-7, from scratch | 1.32x | 1.06x | 1.22x | 371 / 73 | 0.9644 | +0.0002 | 0.7200 | +0.0102 | 119.0 s, 4090 |
| 3-3-3-3, continued by the UpKern protocol | 1.00x | 1.00x | 1.00x | 151 / 59 | 0.9650 | +0.0008 | 0.7508 | +0.0409 | 107.6 s, 4090 |
| nnU-Net | | | | | 0.9546 | -0.0095 | 0.6869 | -0.0230 | 105.8 s, 4090 |

Every UpKern placement gains about 0.001 liver Dice over kernel 3, whatever its
kernels, receptive field or cost, while 3-5-5-7 trained from scratch
gains +0.0002, inside the seed spread. UpKern starts from the trained kernel 3
network, so those runs train for 300 epochs in total against the baseline's
150. MedNeXt's authors ran the matching control on BTCV, kernel 3 retrained
from the trained kernel 3 network, and it gained nothing there (84.00 against
84.01 Dice). On MSD Liver it does not hold: kernel 3 continued the same way,
with nothing enlarged, gains +0.0008, most of the UpKern placements' gain, and
the largest difference between an UpKern placement and it is 0.0003 liver
Dice, inside the seed spread. On tumour, only 5-5-5-5 against kernel 3 exceeds
the seed spread (+0.0465 against 0.0424), and against the continued control it
is +0.0056. On this task, then, a second round of training at kernel 3 matches
the UpKern placements within the seed spread, and the larger kernels add no
accuracy that this design can resolve. The design can resolve a real difference:
MedNeXt-B at kernel 3 beats nnU-Net, trained here for 150 epochs against its
default 1000, by 0.0095 liver Dice, nineteen times the seed spread (paired
Wilcoxon p = 7.4e-05).

That seed spread carries its own caution. The two identically configured runs
that define it differ by 0.0407 tumour Dice, averaged over the 25 validation
cases both runs score, and in this one comparison a paired signed-rank test
across validation cases (two-sided, normal approximation) calls them significantly different at p = 0.049
despite there being no architectural difference to detect; a test across cases
does not see the variation between training runs. A third run of the same
configuration, the kernel 3 baseline above, falls between the pair on both
classes (liver 0.9642 against 0.9639 and 0.9644 over all 27 cases, tumour 0.6815 against 0.6628
and 0.7034, each over 25 scored cases). Single-run ablations on a single fold can manufacture significance
from seed noise, and a replicate is what exposes it here.

## Reproducing

```bash
git clone https://github.com/uday1o1/tensorcore-3d-convolution.git
cd tensorcore-3d-convolution
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python bench/verify_reported_numbers.py   # no GPU: recomputes the derived numbers in its CLAIMED table
python bench/verify_correctness.py     # on a GPU, run this first
python bench/bench_crossover.py 7      # the central result, 7 trials
```

Scripts resolve their own paths, so they run from any working directory.

**What each result needs.** Most of the work reproduces from the clone plus a
CUDA GPU. Only the accuracy arm needs data that is not in the repository: the Medical
Segmentation Decathlon Liver task (CC-BY-SA 4.0), downloaded separately, and a
trained checkpoint.

| Script | Produces | Needs |
|---|---|---|
| `bench/verify_correctness.py` | correctness of every implementation | GPU only |
| `bench/verify_depthwise_indexing.py` | depthwise index validation in float64 against a naive reference | numpy only, no GPU or torch |
| `bench/verify_reported_numbers.py` | checks the derived numbers listed in its `CLAIMED` table against `results/` | nothing, no GPU or torch |
| `bench/bench_crossover.py` | `results/crossover_map_<gpu>.json`, the crossover grid | GPU only |
| `bench/bench_dispatch.py` | `results/dispatch_heldout_<gpu>.json`, held-out rule test | GPU only |
| `bench/bench_training_crossover.py` | `results/training_crossover_<gpu>.json`, forward vs backward vs full step | GPU only |
| `bench/compare_devices.py` | cross-device comparison and prediction audit | nothing, reads `results/` |
| `bench/bench_receptive_field.py` | `results/receptive_field_cost.json`, Part II cost axis; with `--controls --tag controls` adds 5-5-3-3 and 7-5-5-3 (`receptive_field_cost_controls.json`), with `--controls --patch 128 --tag p128` the training patch size (`receptive_field_cost_p128.json`) | GPU + MedNeXt fork |
| `bench/bench_effective_receptive_field.py` | `results/effective_receptive_field.json`, measured reach; with `--controls`, `effective_receptive_field_controls.json` | GPU + MedNeXt fork |
| `bench/analyze_variance_pilot.py` | `results/variance_pilot.json`, the seed spread | the validation summaries of two or more seed runs, passed as paths or found under `$RESULTS_FOLDER`; the pilot pair's training logs are `results/logs/pilot_s1.log` and `pilot_s2.log` |
| `bench/analyze_training_study.py` | `results/training_study.json`, placement and UpKern comparisons with cost and Dice | nothing, reads `results/validation/` and the cost, receptive field and pilot files in `results/` |
| `bench/bench_cudnn_conv9.py` | `results/cudnn_conv9_runs_<gpu>.json`, cuDNN on Im2win's conv9 layer in fresh processes, with the kernels each launched | GPU only |
| `bench/bench_reproduce_im2win.py` | kernel-only and full-accounting ratios on conv9 with cuDNN timed in the same run: 0.90x and 0.65x on the second RTX 3090 host (`results/logs/reproduce_im2win.log`), taking the kernel at the first host's 37.0 TFLOPS; the first host's 1.56x and 1.13x, against its dedicated cuDNN timing run, are in `results/logs/measurements/` | GPU only; the kernel-only figure is a constant measured with `bench/sweep_convs.cpp`, built via `bench/CMakeLists.txt` inside an Im2win clone |
| `bench/bench_end_to_end.py` | whole network substitution cost | GPU + MedNeXt fork |
| `bench/bench_dispatch_network.py` | dispatcher on real networks | GPU + MedNeXt fork |
| `bench/bench_dice_identical_weights.py` | `results/dice_identical_weights.json` | GPU + MedNeXt fork + preprocessed MSD Liver + a trained checkpoint |

The last one takes `--preprocessed` and `--checkpoint`, or reads nnU-Net's own
`$nnUNet_preprocessed` and `$RESULTS_FOLDER`. It reports exactly what is
missing and exits rather than failing obscurely. The dataset is Medical
Segmentation Decathlon Task03 Liver, obtained from its own distributors, and
the checkpoint is produced by training `src/trainers/nnUNetTrainerV2_150ep.py`.
The MedNeXt fork installs from source at the commit `requirements.txt` names.

**Training study.** `scripts/setup_vast.sh train <Trainer>` trains one
configuration from `src/trainers/` on fold 0 and copies its per-case
validation summary to `$BENCH_RESULTS_DIR/validation/`. Train
`nnUNetTrainerV2_MedNeXt_B_k3_150ep_s1` first: the UpKern placements and the
continued control start from its final checkpoint. Copy the summaries into
`results/validation/`, and any regenerated `variance_pilot.json`,
`receptive_field_cost.json` and `effective_receptive_field.json` from
`$BENCH_RESULTS_DIR` into `results/`, before running
`bench/analyze_training_study.py`; it, `compare_devices.py` and
`verify_reported_numbers.py` read only `results/` in the checkout.
The seed spread comes from a separate pair of runs,
`nnUNetTrainerV2_MedNeXt_B_k3_150ep_s1` and `_s2`, trained in their own `WORK`
(run `WORK=<dir> scripts/setup_vast.sh launch setup` there first) so they do
not collide with the baseline, which is a third run of `_s1`: the training
script skips a run whose summary already exists in its results folder. Pass
the pair's two summaries to `bench/analyze_variance_pilot.py`. To train the
UpKern placements on another machine, copy the kernel 3 run's
`model_final_checkpoint.model` there and point `MEDNEXT_UPKERN_SOURCE` at it.

**Environment.** PyTorch 2.11.0+cu128 (CUDA 12.8), cuDNN 9.19.0 and Python
3.12, with torch pinned in `scripts/setup_vast.sh`. The GPU class matters: the
RTX 3090 is the one used in Im2win's own published evaluation, which is what
makes the reproduction comparable. The measurements come from five hosts:

| Host | Used for |
|---|---|
| RTX 3090, driver 595.71.05 | `results/logs/measurements/`, the `rtx3090` sweep files and the variance pilot |
| RTX 4090 | the `rtx4090` sweep files |
| second RTX 4090: driver 580.95.05, AMD EPYC 7742, 400 W | `results/host2/` and the RTX 4090 training runs |
| RTX 3090: driver 580.126.09, AMD Ryzen 9 5950X, 320 W | kernel 3 baseline and 3-5-5-7 UpKern training |
| second RTX 3090: driver 595.71.05, Intel Xeon E5-2673 v4, 320 W | cuDNN conv9 sweep, early-placement controls, 128-cubed cost |

`results/logs/README.md` gives the host of every log.

Two sessions of the same convolutions on the same GPU model can disagree. On
the RTX 3090, 4 of 60 cells change winner between sessions, so single cells near
parity should not be read as settled; `bench/compare_devices.py` reports which
cells two sessions agree on. The sweep scripts alternate which algorithm is
timed first, discard warm-up calls and record the machine with every row. The
`rtx3090` and `rtx4090` sweeps timed cuDNN first on every trial; across the two
`results/host2/` sessions, which alternate, the order effect on dense cells has
a median of 0.999 and ranges from 0.98 to 1.03.

**Running on a rented instance.** `scripts/setup_vast.sh launch setup` installs
the pinned PyTorch build and the MedNeXt fork, downloads and preprocesses MSD
Task03 Liver, and runs a smoke test, detached and resumable stage by stage;
`launch setup-bench` does the same without the dataset, for the GPU
benchmarks that do not need it. It
is the only file in the repository that knows anything about the instance
layout; it writes `env.sh`, which sets `BENCH_RESULTS_DIR` outside the checkout
so fresh results never block `git pull`. Without that variable, output goes to
`results/`. `scripts/setup_vast.sh launch train <Trainer> ...` trains
configurations in sequence and copies each per-case validation summary out of
the run directory as soon as it finishes.

cuDNN shows real run to run variance on this hardware, so the convolution
sweeps report medians of repeated trials, and whole-network and placement
timings average a timed loop after warm-up. On the first RTX 3090 host the
Im2win reproduction compares against the fastest of cuDNN's dedicated timing
runs (23.8 TFLOPS), and a back to back run of the same shape alongside another
measurement reached 42.4; on the second, all 25 fresh processes ran at 41.2 to
41.4 with the same implicit GEMM kernel (`results/cudnn_conv9_runs_rtx3090.json`). Absolute
timings will differ on other hardware, and so can the crossover: 13 of the 54
settled configurations change winner between the RTX 3090 and RTX 4090 hosts.

## Download checkpoints

Every trained model is attached to the
[v1.0 release](https://github.com/uday1o1/tensorcore-3d-convolution/releases/tag/v1.0)
as two files named after the trainer class in `src/trainers/` that produced
it: `<trainer>.model`, the weights, and `<trainer>.model.pkl`, the plans and
trainer settings nnU-Net restores them with. `SHA256SUMS` on the release lists
the sha256 of every file. Each is the final checkpoint of a 150-epoch run on
fold 0 of MSD Liver.

| Trainer | Model | Chain | Training GPU |
|---|---|---|---|
| `nnUNetTrainerV2_MedNeXt_B_k3_150ep_s1` | kernel 3, seed 1 | 1 | RTX 3090 |
| `nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep` | kernel 3, continued from the chain's kernel 3 model | 1 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep` | 3-5-5-7, UpKern from the chain's kernel 3 model | 1 | RTX 3090 |
| `nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep` | 5-5-5-5, UpKern from the chain's kernel 3 model | 1 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_3_3_5_5_150ep` | 3-3-5-5, UpKern from the chain's kernel 3 model | 1 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_scratch_150ep` | 3-5-5-7, from scratch | 1 | RTX 4090 |
| `nnUNetTrainerV2_150ep` | nnU-Net's 3D U-Net | | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_k3_150ep_s3` | kernel 3, seed 3 | 2 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep_from_s3` | kernel 3, continued | 2 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep_from_s3` | 3-5-5-7, UpKern | 2 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep_from_s3` | 5-5-5-5, UpKern | 2 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_k3_150ep_s4` | kernel 3, seed 4 | 3 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep_from_s4` | kernel 3, continued | 3 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep_from_s4` | 3-5-5-7, UpKern | 3 | RTX 4090 |
| `nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep_from_s4` | 5-5-5-5, UpKern | 3 | RTX 4090 |

From the repository root, this downloads three of them and checks them:

```bash
mkdir -p checkpoints
base=https://github.com/uday1o1/tensorcore-3d-convolution/releases/download/v1.0
curl -fL -o checkpoints/SHA256SUMS $base/SHA256SUMS
for t in nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep_from_s3 \
         nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep_from_s3 \
         nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep; do
  for f in $t.model $t.model.pkl; do curl -fL -o checkpoints/$f $base/$f; done
done
(cd checkpoints && sha256sum -c --ignore-missing SHA256SUMS)
```

## Inference

`scripts/predict.py` segments CT volumes with one checkpoint through nnU-Net's
own prediction code, with the settings every training run used for its
validation: mirroring, sliding-window step 0.5, mixed precision and no
post-processing. Given the labels, it scores the predictions with nnU-Net's
evaluator, the code that wrote `results/validation/`, and with `--compare` it
checks every case against a committed summary and exits 1 if any class differs
by more than `--tolerance` (default 1e-3). It needs a CUDA GPU, the packages in
`requirements.txt` with the MedNeXt fork it names, and the two files of the
checkpoint. UpKern and continued checkpoints load on their own,
without the kernel 3 model they started from.

The images are MSD Task03 Liver (CC-BY-SA 4.0) in nnU-Net's raw format. If
`scripts/setup_vast.sh` prepared the data, `source $WORK/env.sh` points
`nnUNet_raw_data_base` at them; otherwise this downloads the archive (about
29 GB) and converts it:

```bash
export nnUNet_raw_data_base=$PWD/nnUNet_raw_data_base
mkdir -p $nnUNet_raw_data_base
curl -fLO https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar
tar -xf Task03_Liver.tar
mednextv1_convert_decathlon_task -i $PWD/Task03_Liver
```

Then this predicts the first three validation cases with each downloaded
checkpoint and compares them with the reported scores:

```bash
RAW=$nnUNet_raw_data_base/nnUNet_raw_data/Task003_Liver
export RESULTS_FOLDER=$PWD/predictions   # a new, empty folder
mkdir -p $RESULTS_FOLDER
for t in nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep_from_s3 \
         nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep_from_s3 \
         nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep; do
  python scripts/predict.py --checkpoint checkpoints/$t.model \
      --input $RAW/imagesTr --output $RESULTS_FOLDER \
      --cases liver_101 liver_11 liver_112 \
      --labels $RAW/labelsTr --compare results/validation/${t}_summary.json
done
```

Without `--cases` it predicts every image in `--input`; without `--labels` it
writes the segmentations, one `.nii.gz` per case in `$RESULTS_FOLDER/<trainer>/`,
and stops.

## Foundation

This project reimplements the windowed method of `TensorConv/im2win`, the open-source release accompanying its most recent paper, and evaluates it inside `MIC-DKFZ/MedNeXt` and `MIC-DKFZ/nnUNet`, both open-source segmentation frameworks; nnU-Net is under active development, while MedNeXt's repository is stable but has not been updated since late 2024. Full citations and links are in `literature-survey.md`.
