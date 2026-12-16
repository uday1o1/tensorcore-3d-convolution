# Raw run logs

Verbatim output from the runs that produced the reported numbers (console
stdout and stderr for the benchmarks and the pilot runs, nnU-Net's own training
logs for the trained runs). The windowed convolution
measurements made with short inline scripts (the Im2win reproduction, the
generality audit, correctness, dimensional scaling, FFT, profiling and the
whole-network substitution) are in `measurements/`, indexed in its own README.

## Benchmarks

| Log | Produced | Regenerate with |
|---|---|---|
| `crossover7.log` | `../crossover_map_rtx3090.json`, dense and depthwise at 7 trials | `python bench/bench_crossover.py 7` |
| `dispatch.log` | `../dispatch_heldout_rtx3090.json`, held-out rule test | `python bench/bench_dispatch.py 5` |
| `traincross.log` | `../training_crossover_rtx3090.json`, forward against full training step | `python bench/bench_training_crossover.py 5` |
| `netdispatch.log` | end-to-end dispatcher at kernel sizes 3 and 5 | `python bench/bench_dispatch_network.py 3 5` |
| `netdispatch79.log` | end-to-end dispatcher at kernel sizes 7 and 9 | `python bench/bench_dispatch_network.py 7 9` |
| `cross4090.log` | `../crossover_map_rtx4090.json` | `python bench/bench_crossover.py 7` |
| `train4090.log` | `../training_crossover_rtx4090.json` | `python bench/bench_training_crossover.py 5` |
| `disp4090.log` | `../dispatch_heldout_rtx4090.json` | `python bench/bench_dispatch.py 5` |
| `crossover_host2_s1.log`, `crossover_host2_s2.log` | `../host2/crossover_map_s1.json`, `../host2/crossover_map_s2.json`, two sessions on the chain 1 RTX 4090 host | `python bench/bench_crossover.py 7`, run twice, renaming the output after each |
| `cudnn_conv9.log` | `../cudnn_conv9_runs_rtx3090.json`, 25 fresh processes on the second RTX 3090 host | `python bench/bench_cudnn_conv9.py 20` |
| `conv9_same_host.log` | the released Im2win conv9 kernel and cuDNN alternated five times on the second RTX 3090 host | `for i in 1 2 3 4 5; do echo "== round $i im2win"; ./sweep 256 64 56 56 64 3 1; echo "== round $i cudnn"; python bench/bench_cudnn_conv9.py 1 \| grep '^run'; done`, with `sweep` built from `bench/CMakeLists.txt` and the conv9 kernel source; each `bench_cudnn_conv9.py` call rewrites `cudnn_conv9_runs_<gpu>.json`, so run this before the `cudnn_conv9.log` sweep |
| `reproduce_im2win.log` | kernel-only and full-accounting ratios on conv9: cuDNN and the window transform timed on the second RTX 3090 host, the Im2win kernel at the 37.0 TFLOPS of `measurements/im2win_conv9_best_mean_30it.log` | `python bench/bench_reproduce_im2win.py` |
| `rf_controls.log` | `../receptive_field_cost_controls.json` | `python bench/bench_receptive_field.py --controls --tag controls` |
| `rf_p128.log` | `../receptive_field_cost_p128.json` | `python bench/bench_receptive_field.py --controls --patch 128 --tag p128` |
| `erf_controls.log` | `../effective_receptive_field_controls.json` | `python bench/bench_effective_receptive_field.py --controls` |
| `cost_repeats_and_reach_regression.log` | `../receptive_field_cost_repeat_r1.json` to `_r5.json`, five invocations on the chain 2 RTX 4090 host; then the reach script at `c414eae` and the current one on the noise input, with identical values | `for i in 1 2 3 4 5; do python bench/bench_receptive_field.py --controls --patch 128 --tag repeat_r$i; done`, then `git show c414eae:bench/bench_effective_receptive_field.py > bench/erf_c414eae.py && python bench/erf_c414eae.py` and `python bench/bench_effective_receptive_field.py` (both rewrite `effective_receptive_field.json`; set `BENCH_RESULTS_DIR` to keep the committed one) |
| `placement_flops.log` | `../placement_flops.json`, parameters and FLOPs of the six placements at patch 128, batch 2, counted from layer shapes on the meta device | `python bench/bench_receptive_field.py --count-only --controls --patch 128` |
| `readme_inference_test.log` | `../readme_inference_test/`, the per-case summaries of a fresh clone that follows the README's "Download checkpoints" section and the second block of its "Inference" section (the data was already prepared) on the chain 2 RTX 4090 host, with no kernel 3 base checkpoint anywhere on the disk; each checkpoint's per-class Dice is compared with its committed summary at tolerance 0.001 | the two README sections, at the commit in the log's first line |
| `release_check_rtx3090.log`, `host_rtx3090_release_check.txt` | a fresh clone at commit 4c84bd1 on an RTX 3090 (torch 2.11.0, CUDA 12.8): the checksum check of four downloaded checkpoints, then the README's prediction block plus the chain 2 5-5-5-5 model on liver_101, each checkpoint's per-class Dice compared with its committed summary at tolerance 0.001 | the "Download checkpoints" and "Inference" sections at that commit, with only the three cases' images and labels downloaded and converted by `mednextv1_convert_decathlon_task` |
| `erf_real.log` | `../effective_receptive_field_real_initialized.json`, reach of the initialized networks on 20 real CT patches | `python bench/bench_effective_receptive_field.py --real --controls` |
| `erf_real_chain1.log` | `../effective_receptive_field_real_trained_chain1.json`, reach of chain 1's six checkpoints on the same patches | `python bench/bench_effective_receptive_field.py --real --checkpoint <checkpoints> --tag chain1` |
| `erf_real_chains23.log` | `../effective_receptive_field_real_trained_chains23.json`, reach of the eight checkpoints of chains 2 and 3 on the same patches, on the chain 3 RTX 4090 host | `python bench/bench_effective_receptive_field.py --checkpoint <checkpoints> --tag chains23` (`--checkpoint` implies `--real`) |
| `commands_chain2_host.log`, `commands_chain3_host.log` | the setup, training, measurement and test steps on the chain 2 and chain 3 RTX 4090 hosts, with start times (UTC), in order, some as one-line notes; line 17 of the chain 2 log measured chain 2's four checkpoints alone, and the chain 3 host's run on all eight replaces it | the logged commands |
| `verify_correctness.log` | correctness of every implementation, second RTX 3090 host | `python bench/verify_correctness.py` |
| `setup_bench.log` | provisioning of the second RTX 3090 host, with its smoke test | `scripts/setup_vast.sh launch setup-bench` |

`bench_dispatch_network.py` writes `../dispatch_network.json`; the two
`netdispatch` runs have no JSON, so their numbers live in these logs.
`dispatch.log` and `disp4090.log` both check their preflight against fixed
RTX 3090 ratios (0.63, 1.45, 0.84, 1.28, 0.62, the same winners as
`../crossover_map_rtx3090.json`, which gives 0.65, 1.42, 0.84, 1.28, 0.65), not
against the device's own map; that affects only the gate, not the measurement,
since the held-out comparison times both algorithms directly.

The `rtx3090` and `rtx4090` sweeps timed cuDNN first: on every trial in the
crossover and held-out sweeps, and as a block of all cuDNN trials before all
windowed ones in the training sweep. The scripts in `bench/` alternate the
order. The `rtx4090` logs come from
`git show 504759c^:bench/bench_crossover.py`,
`git show 504759c^:bench/bench_training_crossover.py` and
`git show 81839ef:bench/bench_dispatch.py`, which also has the fixed RTX 3090
preflight and declares HOLDS on any margin; the `rtx3090` logs come from
older versions of the same scripts, which time in the same order and write no
device fields.

## Training

The `train_*.log` files are nnU-Net's own training logs
(`fold_0/training_log_*.txt` in each run directory), renamed; `pilot_s1.log`
and `pilot_s2.log` are the console output of the two pilot runs. Both carry
per-epoch losses, the online Dice estimate and epoch time. The
`<trainer>_training_log.txt` files are the copies `scripts/setup_vast.sh train`
writes: nnU-Net's training log of each session, in order, each behind a
`=== session <file> ===` line. The scores reported for each run are the per-case summaries in
`../validation/` (for the two pilot runs, `../variance_pilot.json`), not the
online estimate here.

| Log | Run | Training host |
|---|---|---|
| `pilot_s1.log`, `pilot_s2.log` | MedNeXt-B kernel 3, seeds 1 and 2, the seed-spread pair behind `../variance_pilot.json` | not recorded: the pilot logs and `../variance_pilot.json` carry no GPU line |
| `train_k3_s1.log` | MedNeXt-B kernel 3, the baseline and UpKern source | RTX 3090, `../validation/training_host_rtx3090.txt` |
| `train_place_3_5_5_7.log` | 3-5-5-7, UpKern from the kernel 3 run | RTX 3090, `../validation/training_host_rtx3090.txt` |
| `train_place_3_3_5_5.log` | 3-3-5-5, UpKern from the kernel 3 run | RTX 4090, `../validation/training_host_rtx4090.txt` |
| `train_place_5_5_5_5.log` | 5-5-5-5, UpKern from the kernel 3 run | RTX 4090, `../validation/training_host_rtx4090.txt` |
| `train_place_3_3_3_3_continued.log` | kernel 3 continued from the kernel 3 run, the UpKern control | RTX 4090, `../validation/training_host_rtx4090.txt` |
| `train_place_3_5_5_7_scratch.log` | 3-5-5-7, from scratch | RTX 4090, `../validation/training_host_rtx4090.txt` |
| `train_nnunet.log` | nnU-Net, same plans and fold | RTX 4090, `../validation/training_host_rtx4090.txt` |
| `nnUNetTrainerV2_MedNeXt_B_k3_150ep_s3_training_log.txt` | MedNeXt-B kernel 3, seed 3, the base of chain 2 | chain 2 RTX 4090 host |
| `nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep_from_s3_training_log.txt` | kernel 3 continued from chain 2's base | chain 2 RTX 4090 host |
| `nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep_from_s3_training_log.txt` | 3-5-5-7, UpKern from chain 2's base | chain 2 RTX 4090 host |
| `nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep_from_s3_training_log.txt` | 5-5-5-5, UpKern from chain 2's base | chain 2 RTX 4090 host |
| `nnUNetTrainerV2_MedNeXt_B_k3_150ep_s4_training_log.txt` | MedNeXt-B kernel 3, seed 4, the base of chain 3 | chain 3 RTX 4090 host |
| `nnUNetTrainerV2_MedNeXt_B_place_3_3_3_3_continued_150ep_from_s4_training_log.txt` | kernel 3 continued from chain 3's base | chain 3 RTX 4090 host |
| `nnUNetTrainerV2_MedNeXt_B_place_3_5_5_7_150ep_from_s4_training_log.txt` | 3-5-5-7, UpKern from chain 3's base | chain 3 RTX 4090 host |
| `nnUNetTrainerV2_MedNeXt_B_place_5_5_5_5_150ep_from_s4_training_log.txt` | 5-5-5-5, UpKern from chain 3's base | chain 3 RTX 4090 host |

Each run is regenerated with `scripts/setup_vast.sh train <Trainer>`, where the
trainer is the file of the same name in `src/trainers/`. The UpKern and
continued runs need their chain's kernel 3 run's final checkpoint
(`nnUNetTrainerV2_MedNeXt_B_k3_150ep_s1` for chain 1, `_s3` and `_s4` for the
`_from_s3` and `_from_s4` trainers), so that run trains first.

## Hosts

PyTorch 2.11.0+cu128 (CUDA 12.8) with cuDNN 9.19.0 on every host listed below
except the one behind the `rtx3090` sweeps, whose logs record no versions.

- RTX 3090, driver 595.71.05 (`measurements/host_rtx3090_main_versions.log`):
  the windowed convolution measurement logs in `measurements/`. The `rtx3090`
  sweeps ran on an RTX 3090 whose logs record no host details.
- RTX 4090, sm_89, 128 SMs: the `rtx4090` sweeps.
- Chain 1 RTX 4090 host, driver 580.95.05, AMD EPYC 7742, 400 W power limit
  (`../host2/host.txt`, `../validation/training_host_rtx4090.txt`): the two
  `host2` crossover sessions and chain 1's RTX 4090 training runs.
- RTX 3090 training host, driver 580.126.09, AMD Ryzen 9 5950X, 320 W power
  limit (`../validation/training_host_rtx3090.txt`).
- Second RTX 3090, driver 595.71.05, Intel Xeon E5-2673 v4, 320 W power limit
  (`host_rtx3090_second.txt`): the conv9 reproduction, the alternated conv9
  runs and the cuDNN conv9 sweep, the correctness run and its provisioning, the
  early-placement controls and the 128-cubed cost.
- Chain 2 RTX 4090 host, driver 620.73.04, AMD EPYC 7642, 450 W power limit
  (`host_rtx4090_chain2.txt`): chain 2's training runs, the five cost
  benchmark repeats, the reach on CT patches of the initialized networks and
  of chain 1's checkpoints, and the README inference test.
- Chain 3 RTX 4090 host, driver 595.99.02, AMD EPYC 7702, 450 W power limit
  (`host_rtx4090_chain3.txt`): chain 3's training runs and the reach of the
  trained networks of chains 2 and 3.
