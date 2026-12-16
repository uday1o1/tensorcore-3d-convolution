# Where Should a 3D Segmentation Network Pay for a Large Kernel?

Cost, reach and accuracy of kernel placement in MedNeXt, and whether a faster
convolution algorithm changes the price.

**Author:** Uday Arora. **Paper:** [`paper/main.pdf`](paper/main.pdf). **Video:** [youtu.be/5mSBf04tfWI](https://youtu.be/5mSBf04tfWI).

## What it asks and finds

Large 3D kernels are expensive: the work of a depthwise convolution grows with
the cube of the kernel size. This project asks where in a segmentation network
that cost is worth paying, and whether larger kernels buy accuracy once
training length is controlled. The paper gives the spread over chains,
benchmark repeats and CT patches behind its trained, cost and reach results,
and the From paper to code section below maps its figures and tables to the
code and data behind them. In short:

- **Windowed convolution does not lower the price.** Windowed convolution
  (Im2win) reports 1.4 times cuDNN's overall Tensor Core throughput over twelve
  benchmark layers. With its window transform charged, the released kernel
  would run at 0.65 times cuDNN's speed on one of those layers on our reference
  host (1.13 on the other RTX 3090, Host 1 in the paper's Fig. 2, where cuDNN's
  own speed was unstable). A
  shape-generic implementation, verified against cuDNN, loses to it in
  all 29 configurations of nnU-Net's 2D and 3D encoder layers (10 2D layers,
  and 10 3D layers of which 9 were also timed in the second window layout), and
  inside nnU-Net's 3D U-Net it gives nearly identical segmentations at 2.34 times
  cuDNN's latency and 3.9 times its memory. It wins mainly for dense
  convolution with large kernels (26 of 60 dense configurations on an RTX 3090,
  11 of the 12 at 240 channels and kernel size 5 or more), and
  in 2 of 60 depthwise configurations on an RTX 3090 and 0 of 60 on an RTX 4090.
- **Placement sets the price.** On the RTX 4090 that trained chain 2, MedNeXt with large kernels in the deep levels (3-5-5-7) takes 1.26
  times kernel 3's training step and at random initialization reaches further
  than enlarging every level (5-5-5-5), which takes 1.96 times. The mirrored
  placements 5-5-3-3 and 7-5-5-3, which move the large kernels to the shallow
  levels, take 1.90 and 3.12 times as long and add no reach at random
  initialization. Trained, 3-5-5-7 reaches 3.9 voxels further than kernel 3
  trained as long (+2.7 to +4.6 in each chain).
- **Larger kernels do not resolve a liver Dice gain across three chains.** Trained on MSD
  Liver over three paired chains, 3-5-5-7 and 5-5-5-5 gain +0.00031 and
  +0.00030 liver Dice over kernel 3 trained for the same extra 150 epochs,
  neither resolved (Holm-adjusted p = 0.26 for both). A gain of 0.002, the size
  MedNeXt reports for uniform kernel 5 on BTCV and AMOS22 (0.0022 and 0.0024,
  averaged and rounded down), is excluded for both, and kernel 3 passes a
  non-inferiority test at margin 0.001 against 5-5-5-5. Tumour Dice is reported,
  not tested: 5-5-5-5 has the highest of the three arms in every chain.

## Layout

| Path | Contents |
|---|---|
| `paper/` | the paper (`main.tex`, `main.pdf`); `make_numbers.py`, which computes every result number in it from `results/` into `numbers.tex`; the figure scripts in `figures/`; `build.sh`, which rebuilds all of it |
| `src/` | shape-generic windowed convolution for 2D and 3D, FFT convolution, the drop-in `nn.Conv3d` replacement, the shape-aware dispatcher, the per-stage kernel placement utilities (`kernel_placement.py`), and in `trainers/` the nnU-Net trainer of every trained model; see `src/README.md` |
| `bench/` | correctness checks, the benchmarks, and the analysis of the trained comparison (`analyze_training_study.py`, checked by `test_training_study_stats.py`) |
| `scripts/` | `setup_vast.sh`, which provisions a GPU instance and trains, and `predict.py`, inference from a released checkpoint |
| `results/` | every measurement the paper uses: benchmark JSON, per-case validation summaries in `validation/`, and the raw run logs in `logs/`, indexed in `logs/README.md` with the host of each log that records one |
| `analysis_plan.md` | the tests, decision rules and wording of the trained comparison, committed before the first replicate run |

## Environment

Python 3.12, PyTorch 2.11.0 with CUDA 12.8 and cuDNN 9.19, and an NVIDIA GPU
for everything except the analysis and the paper build:

```bash
git clone https://github.com/uday1o1/tensorcore-3d-convolution.git
cd tensorcore-3d-convolution
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
git clone https://github.com/MIC-DKFZ/MedNeXt.git ../MedNeXt
git -C ../MedNeXt checkout 0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba
(cd ../MedNeXt && pip install -e .)
```

MedNeXt is a fork of nnU-Net v1 that is not on PyPI; training, inference and
the network benchmarks import it. Its preprocessing carries a stale module
name, which `scripts/setup_vast.sh` patches (see `requirements.txt`). Scripts
resolve their own paths, so they run from any working directory.

## Checks that need no GPU

These need only numpy, scipy and matplotlib, not PyTorch or MedNeXt, so they
run on any machine:

```bash
pip install numpy==2.5.3 scipy==1.18.1 matplotlib==3.10.6
python bench/verify_reported_numbers.py     # the numbers in its CLAIMED list (from README.md, src/README.md and code comments), rechecked against results/ and, for three numbers taken from published papers (1.4, 0.0022 and 0.0024), against the values cited in paper/make_numbers.py
python bench/test_training_study_stats.py   # the trained comparison's tests against scipy's
python bench/analyze_training_study.py      # rewrites results/training_study.json from the summaries
paper/build.sh                              # numbers, figures and PDF from results/, then its checks
```

`paper/build.sh` also needs [tectonic](https://tectonic-typesetting.github.io/)
and `pdftotext` from poppler.

## Training

Every model trains for 150 epochs on fold 0 of MSD Task03 Liver with nnU-Net's
plans `nnUNetPlansv2.1_trgSp_1x1x1`, one trainer class in `src/trainers/` per
model. The comparison is three chains. Each chain has its own MedNeXt-B kernel
3 base (seeds 1, 3 and 4), and three arms train 150 more epochs from that
base's final checkpoint: kernel 3 continued unchanged, the control for the
extra training, and 3-5-5-7 and 5-5-5-5, both initialized by UpKern. Chain 1
also has 3-3-5-5 with UpKern and 3-5-5-7 from scratch, and the study has one
run of nnU-Net's 3D U-Net.

On a GPU instance, `scripts/setup_vast.sh launch setup` installs the pinned
environment, downloads and preprocesses the dataset and runs a smoke test,
detached and resumable. Then, for chain 2:

```bash
scripts/setup_vast.sh launch train nnUNetTrainerV2_MedNeXt_B_k3_150ep_s3 \
    nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep_from_s3 \
    nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep_from_s3 \
    nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep_from_s3
```

trains the four in order and copies each run's per-case validation summary to
`$BENCH_RESULTS_DIR/validation/` when it finishes; chain 3 is the same with
`s4`. The runs of chains 2 and 3 were started one at a time as
`scripts/setup_vast.sh train <trainer>`, which runs the same steps in the
foreground; `results/logs/commands_chain2_host.log` and
`commands_chain3_host.log` record, with start times, the setup, training,
measurement and test steps on the two hosts, some as one-line notes (the exact
benchmark commands are in `results/logs/README.md`). The arms of chains 2 and 3 load their chain's base from its nnU-Net
output folder on the same machine, and refuse to start without it or from any
other file. Chain 1's arms load the seed 1 base from `MEDNEXT_UPKERN_SOURCE`,
which `setup_vast.sh` sets. Chains 2 and 3 each trained on one RTX 4090, so
every comparison within them is on one host; chain 1's base and 3-5-5-7 arm
trained on an RTX 3090 and its other arms on an RTX 4090 (see Hardware).

The script keeps data, outputs and logs under `WORK` (default `/workspace`)
and expects the Python environment at `VENV` (default `/venv/main`), the layout
of Vast.ai's PyTorch image; set both to run it on another machine. Each run is
the nnU-Net call `OMP_NUM_THREADS=1 mednextv1_train 3d_fullres <trainer>
Task003_Liver 0 --use_compressed_data -p nnUNetPlansv2.1_trgSp_1x1x1`, made
after `source $WORK/env.sh`, which sets nnU-Net's data and output paths.

On an RTX 4090 a run's training log spans 5.2 to 5.5 hours for kernel 3, 5.8 to 5.9 for
3-5-5-7 and 8.3 to 8.5 for 5-5-5-5, validation included, so one chain is about
25 GPU-hours (the chain 2 and 3 training logs). The benchmarked training step
of kernel 3 at the training patch and batch, without deep supervision, peaks at
20.13 GB of allocated GPU memory (the paper's Table I), and `setup_vast.sh`
asks for 100 GB of free disk. nnU-Net's data augmentation
is not seeded, so a retrained run matches its committed summary only within
the run-to-run spread.

## Evaluation

Each run ends with nnU-Net's validation on the 27 fold 0 cases, with
mirroring and no post-processing, and its per-case summary is committed as
`results/validation/<trainer>_summary.json`. From those summaries and the cost
and reach files, `bench/analyze_training_study.py` writes
`results/training_study.json`: Dice per arm, the paired differences within
each chain, and the tests and wording fixed in `analysis_plan.md`. Reach is
measured by `bench/bench_effective_receptive_field.py`: `--real --controls` for the
initialized networks on CT patches, `--real --checkpoint <files>` for trained
ones.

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

A fresh clone at commit 4c84bd1 ran this block on an RTX 3090, with the chain 2
5-5-5-5 model on liver_101 added: the downloaded files match `SHA256SUMS`, and
every per-class Dice matches its committed summary, the largest difference
6.65e-05 (`results/logs/release_check_rtx3090.log`).

## Benchmarks

Most of the work reproduces from the clone and a CUDA GPU. The commands and
logs behind the benchmark results the paper uses are in
`results/logs/README.md` and `results/logs/measurements/README.md`.

| Script | Produces | Needs |
|---|---|---|
| `bench/verify_correctness.py` | correctness of every implementation against cuDNN | GPU |
| `bench/verify_depthwise_indexing.py` | depthwise index validation in float64 against a naive reference | numpy only |
| `bench/bench_crossover.py` | `results/crossover_map_<gpu>.json`, the crossover grid | GPU |
| `bench/bench_dispatch.py` | `results/dispatch_heldout_<gpu>.json`, the held-out test of the shape rule | GPU |
| `bench/bench_training_crossover.py` | `results/training_crossover_<gpu>.json`, forward, backward and full step | GPU |
| `bench/compare_devices.py` | the comparison between devices and sessions | nothing, reads `results/` |
| `bench/bench_cudnn_conv9.py` | `results/cudnn_conv9_runs_<gpu>.json`, cuDNN on Im2win's conv9 layer in fresh processes, with the kernels each launched | GPU |
| `bench/bench_reproduce_im2win.py` | kernel-only and full-accounting ratios on conv9, with cuDNN timed in the same run | GPU; the kernel-only figure is a constant measured with `bench/sweep_convs.cpp`, built through `bench/CMakeLists.txt` inside an Im2win clone |
| `bench/bench_end_to_end.py` | the whole-network substitution cost | GPU, MedNeXt |
| `bench/bench_dispatch_network.py` | the dispatcher on whole networks | GPU, MedNeXt |
| `bench/bench_dice_identical_weights.py` | `results/dice_identical_weights.json`, Dice of the two convolution paths on identical weights | GPU, MedNeXt, preprocessed MSD Liver, a trained checkpoint |
| `bench/bench_receptive_field.py` | parameters, FLOPs, training step time, peak memory and inference per placement; `--controls --patch 128 --tag repeat_r<i>`, run five times, gives the paper's cost table, and `--count-only --controls --patch 128` its FLOPs | GPU, MedNeXt (`--count-only` needs no GPU) |
| `bench/bench_effective_receptive_field.py` | reach per placement: `--real --controls` on CT patches for initialized networks, `--real --checkpoint <files>` for trained ones | GPU, MedNeXt, preprocessed MSD Liver for `--real` |
| `bench/analyze_variance_pilot.py` | `results/variance_pilot.json`, the seed pair; the committed file is its output on the two pilot runs' validation summaries, which are not in the repository (it keeps their means, spreads and tests) | two or more validation summaries |
| `bench/analyze_training_study.py` | `results/training_study.json` | nothing, reads `results/` |

`results/receptive_field_cost*.json` without `repeat` in the name and
`results/effective_receptive_field*.json` without `real` are single
measurements on RTX 3090 hosts; the `controls` and `p128` files have their
logs in `results/logs/`, and the paper uses the `repeat` and `real` files.
The `gflops` field of the cost files charges each transposed convolution once
per output voxel; the paper's FLOPs come from `results/placement_flops.json`.

## From paper to code

Every result number in the paper's text and tables is a macro in `paper/numbers.tex`,
computed by `paper/make_numbers.py` from the files below; `paper/build.sh`
regenerates them, the figures and the PDF.

| Paper | Produced by | Data |
|---|---|---|
| Fig. 1, training design | `paper/figures/design.tex` | |
| Fig. 2 and the conv9 text of Section IV-A, Im2win's conv9 layer on two hosts | `paper/figures/fig_accounting.py`, `bench/bench_reproduce_im2win.py`, `bench/bench_cudnn_conv9.py` | `results/logs/measurements/`, `results/logs/reproduce_im2win.log`, `results/logs/conv9_same_host.log`, `results/logs/cudnn_conv9.log`, `results/cudnn_conv9_runs_rtx3090.json` |
| Fig. 3, crossover map | `bench/bench_crossover.py` (the logged run used an older version, `git show e76fbbf:bench/bench_crossover.py`, which timed cuDNN first and wrote `results/crossover_map.json`), `paper/figures/fig_crossover.py` | `results/crossover_map_rtx3090.json`, `results/logs/crossover7.log` |
| Table I, cost and reach | `bench/bench_receptive_field.py --controls --patch 128 --tag repeat_r<i>` (5 times) and `--count-only --controls --patch 128`, `bench/bench_effective_receptive_field.py --real --controls` and `--real --checkpoint <files>` | `results/receptive_field_cost_repeat_r1.json` to `_r5.json`, `results/placement_flops.json`, `results/effective_receptive_field_real_*.json` |
| Fig. 4, cost against reach | `paper/figures/fig_cost_reach.py` | as Table I |
| Table II, validation Dice | nnU-Net validation, `bench/analyze_training_study.py` | `results/validation/`, `results/training_study.json` |
| Table III, paired differences | `bench/analyze_training_study.py` | `results/training_study.json` |
| Table IV, tested statements | `bench/analyze_training_study.py` | `results/training_study.json`, `analysis_plan.md` |
| Fig. 5, liver Dice gain against cost | `paper/figures/fig_contrasts.py` | `results/training_study.json`, and the step times of Table I |
| Fig. 6, learning curves | `paper/figures/fig_curves.py` | the training logs in `results/logs/` |
| Section IV-A text | `bench/bench_training_crossover.py`, `bench/bench_dice_identical_weights.py`, `bench/compare_devices.py`, `bench/bench_end_to_end.py` | the `training_crossover_*`, `crossover_map_rtx4090` and `dice_identical_weights` files in `results/`, with their logs, and `results/logs/measurements/` (generality audit, nnU-Net layer shapes, whole-network substitution) |
| Section V, per-layer dispatch | `bench/bench_dispatch.py`, `bench/bench_dispatch_network.py` | the `dispatch_heldout_*` files in `results/`, `results/logs/dispatch.log`, `disp4090.log`, `netdispatch.log`, `netdispatch79.log` |
| Seed pair (Section V) | `bench/analyze_variance_pilot.py` | `results/variance_pilot.json`, `results/logs/pilot_s1.log`, `pilot_s2.log` |

## Hardware

PyTorch 2.11.0+cu128 with cuDNN 9.19.0 on every host below except the `rtx3090`
sweep host, whose logs record no versions.
`results/logs/README.md` gives the host of every log that records one.

| Host | Used for |
|---|---|
| RTX 3090, driver 595.71.05 | `results/logs/measurements/` |
| RTX 3090, not recorded | the `rtx3090` sweeps |
| RTX 4090 | the `rtx4090` sweeps |
| RTX 4090, driver 580.95.05, AMD EPYC 7742, 400 W | `results/host2/` and chain 1's RTX 4090 runs |
| RTX 3090, driver 580.126.09, AMD Ryzen 9 5950X, 320 W | chain 1's kernel 3 base and 3-5-5-7 UpKern |
| RTX 3090, driver 595.71.05, Intel Xeon E5-2673 v4, 320 W | the conv9 reproduction and cuDNN sweep (the reference host), the early-placement controls and the 128-cubed cost |
| RTX 4090, driver 620.73.04, AMD EPYC 7642, 450 W | chain 2, the five cost repeats, the reach on CT patches of the initialized networks and of chain 1, and the README inference test |
| RTX 4090, driver 595.99.02, AMD EPYC 7702, 450 W | chain 3 and the trained reach of chains 2 and 3 |

Two sessions of the same convolutions on the same GPU model can disagree near
parity, so the convolution sweeps report medians of repeated trials and
`bench/compare_devices.py` reports which cells two sessions agree on.

## Foundation

This project reimplements the windowed method of `TensorConv/im2win`, the
open-source release accompanying its most recent paper, and evaluates it inside
`MIC-DKFZ/MedNeXt` and `MIC-DKFZ/nnUNet`, both open-source segmentation
frameworks. Full citations are in the paper. MIT License.
