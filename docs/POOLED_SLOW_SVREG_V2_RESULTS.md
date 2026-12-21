# Pooled Slow SVReg v2: training and evaluation results

**Run:** `active_matter-4frames-cnn-jepa-pooled-slow-svreg-v2` · Slurm job 59670 (training), job 60692 (evaluation) · W&B run `active_matter-4frames-cnn-jepa-pooled-slow-svreg-v2` (offline, synced later)
**Owner:** Jett · **Trained:** 2026-12-06 01:53 to 11:20 (US Eastern) · **Seed:** 42

All numbers below were read from the files in `Z:\DSGA-1008\slow_svreg_results\`: the training log `jepa-59670.out`, the evaluation log `jepa-eval-60692.out`, the W&B run folder `offline-run-20261206_015316-.../`, and `active_matter-4frames-cnn-jepa-pooled-slow-svreg-v2/` (`results.json`, `meta.json`, `train/val/test.npz`, and the score.py input `pooled-slow-svreg-v2.npz`). VICReg numbers come from `Z:\DSGA-1008\active_matter-4frames-cnn-jepa-vicreg\` and `docs\VICREG_RESULTS.md`. The loss design is described in `docs\POOLED_SLOW_SVREG_V2.md`. Figures and the scripts that produced them are in `docs\pooled_slow_svreg_v2_results\`.

---

## 1. Headline

Official protocol and receipt: `score.py --test` (receipt `file fc5aa59ee40f  score.py da90da7af110`) (z-scored features and labels, Ridge with λ selected on val, kNN with k selected on val, all stride-1 windows). Lower is better.

| Test MSE (z-scored labels) | α (alpha) | ζ (zeta) | **Mean** | VICReg mean (receipt) | Change vs VICReg |
|---|---|---|---|---|---|
| Predict train mean (no model) | 0.747 | 0.975 | **0.861** | 0.861 | |
| **Linear (ridge, λ = 0.001)** | **0.0278** | **0.3777** | **0.2027** | 0.2708 | **-25%** |
| **kNN (k = 10)** | **0.0087** | 0.5858 | **0.2973** | 0.3073 | -3% |

| Val MSE | Linear | kNN |
|---|---|---|
| Pooled Slow SVReg v2 | **0.202** | 0.251 |
| VICReg | 0.259 | **0.241** |

- **No collapse, and a clear improvement on the linear probe.** Linear test MSE drops from 0.271 (VICReg) to 0.203, and val and test agree (0.202 vs 0.203). α becomes almost perfectly linearly decodable (0.028, versus 0.098 for VICReg), and ζ also improves (0.378 versus 0.444).
- **kNN is roughly tied with VICReg.** kNN recovers α nearly perfectly (0.009) but is worse on ζ (0.586 versus 0.491), so the mean is 0.297 against 0.307 on test, and slightly worse on val (0.251 against 0.241).
- **The val loss rise after epoch 10 is a measurement artefact of unshuffled val batches, not overfitting.** Section 5 shows that the train/val gap in `pooled_std` is reproduced almost exactly by the clean evaluation features once batch composition is matched. The input-noise explanation is ruled out: the val loader also adds noise with std 1.0.
- **Strong dimensional concentration.** The pooled features are effectively 4-dimensional (99% of variance in 4 principal components, RankMe 4.8 versus 31.7 for VICReg). The pooled floor is met by a few very large directions, which is a known weakness of an isotropic sliced floor (section 7).

**Official receipt.** `score.py --test` was run on the cluster on 2026-12-06 (`/scratch/$USER/eval/score.py`, unmodified) and confirms the numbers above:

```text
MSE on test
file                        F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
pooled-slow-svreg-v2.npz    4    0.0278    0.3777  0.2027  0.001  0.0087  0.5858  0.2973  10

receipt pooled-slow-svreg-v2.npz  file fc5aa59ee40f  score.py da90da7af110  F 4  d 128  linear 0.2027  kNN 0.2973
```

VICReg was scored with the same score.py (same hash `da90da7af110`), so the two receipts are directly comparable:

```text
file                        F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
vicreg.npz                  4    0.0981    0.4435  0.2708      1  0.1238  0.4908  0.3073  10

receipt vicreg.npz  file 118ebfd61b11  score.py da90da7af110  F 4  d 128  linear 0.2708  kNN 0.3073
```

The v2 receipt matches the two earlier computations to the fourth decimal: the `score_protocol` block written by `eval_probe.py` in job 60692, and a re-run of the unmodified `score.py` probe functions on the same `.npz`. score.py also passed its check of every sample id and label against the raw dataset. Command used (it creates the receipt folder first, since `tee` fails if it is missing):

```bash
export USER=${USER:-$(whoami)}
singularity exec --bind /scratch/$USER --overlay /scratch/$USER/envs/jepa.ext3:ro \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif /bin/bash -c "
  source /ext3/env.sh
  mkdir -p /scratch/$USER/fall26/score
  python /scratch/$USER/eval/score.py --test --data /scratch/$USER/data/active_matter \
    /scratch/$USER/fall26/eval/active_matter-4frames-cnn-jepa-pooled-slow-svreg-v2/pooled-slow-svreg-v2.npz \
    | tee /scratch/$USER/fall26/score/pooled-slow-svreg-v2_test_receipt.txt
"
```

![Test MSE vs VICReg](pooled_slow_svreg_v2_results/figures/fig4_test_mse_vs_vicreg.png)

---

## 2. Setup

### Code
- Team repo `DL-JEPA`, commit `830c1bbf6a2e707751e8ba02ef26a443b70eee49` per W&B metadata (VICReg ran at `832af2d`).
- Baseline plus checkpoint/resume, seed 42, GPU-hour and peak-memory logging, and the Pooled Slow SVReg v2 loss (`physics_jepa/pooled_slow_svreg.py`). Everything except the anti-collapse term matches the VICReg run, including the deliberately unfixed LR-warmup and grad-accumulation bugs.
- Command: `python -m physics_jepa.train_jepa configs/train_activematter_pooled_slow_svreg.yaml train.run_name=pooled-slow-svreg-v2`

### Data
- The Well `active_matter`, 11 channels, frames resized 256 to 224 (bilinear).
- 4-frame context window, stride 1, target = next 4 frames (offset 1). Gaussian input noise with std 1.0 is added to context and target **in both the train and the val loader** (the log prints "Adding Gaussian noise with std 1.0" before both "Found 12950 examples" and "Found 1776 examples"; `get_val_dataloader_from_cfg` passes `cfg.train.noise_std`). Evaluation features are extracted without noise.
- Windows: **12,950 train** (175 trajectories), **1,776 val** (24), **1,924 test** (26). The train loader shuffles; the val loader does not (`shuffle=False` in `get_val_dataloader`), so each val micro-batch is 8 consecutive windows of one trajectory.

### Model
Identical to the VICReg run: `ConvEncoder` (dims [16, 32, 64, 128, 128], res blocks [3, 3, 3, 9, 3], output (B, 128, 14, 14), **2,056,304** parameters), 2D conv predictor (801,664 parameters), 2.86M total. One shared encoder for context and target, no EMA, no stop-gradient. The loss module has no parameters.

### Objective

$$
\mathcal{L} = 2\,\mathcal{L}_{\text{pred}} + 10\,R_{\text{tok}} + 10\,R_{\text{glob}} + 0.5\,R_{\text{slow}}
$$

- $R_{\text{tok}}$: sliced variance floor (512 random directions, γ = 1.0) on tokens centred per position across the 16 context and target maps of the micro-batch.
- $R_{\text{glob}}$: sliced variance floor (γ = 0.5) on mean-pooled 128-d vectors, live rows plus a detached queue of up to 512 rows from the same accumulation window, gradient rescaled by rows/live rows.
- $R_{\text{slow}}$: ratio of context-target distance of the last 16 pooled channels to twice their within-batch variance.

The logged totals reproduce this formula exactly (final val: 2·0.0271 + 10·0.3258 + 10·0.0046 + 0.5·1.0833 = 3.900).

### Optimisation
| Setting | Value |
|---|---|
| Loss weights | sim 2, `lam_tok` 10, `lam_glob` 10, `beta` 0.5; `gamma_tok` 1.0, `gamma_glob` 0.5, `num_dirs` 512, `num_slow` 16, `queue_rows` 512, `min_glob_rows` 32 |
| Epochs | 30 |
| Micro-batch / target global batch | 8 / 256 (32 grad-accumulation steps) |
| LR | 1e-3, cosine to 1e-6; log shows `warmup_steps 0, total_updates 1517` (same bug as VICReg) |
| Weight decay | 0.05 |
| Hardware | 1x NVIDIA A100-SXM4-40GB, node b-19-74, 10 CPUs, account `ds_ga_1008_002-2026fa` |
| Software | Python 3.11.18, CUDA 13.3 driver |

---

## 3. Compute

| Item | Pooled Slow SVReg v2 | VICReg | Source |
|---|---|---|---|
| Wall-clock training time | **9 h 27 min** (34,025 s) | 9 h 38 min | W&B `_runtime`, tqdm `9:27:05` |
| GPU-hours (training) | **9.45 A100-hours** | about 9.6 | `gpu/hours` (logged, kept in `last.pt`) |
| Time per epoch | 18.9 min (1,134 s) | 19.3 min | tqdm |
| Minutes per 100 micro-batches | **1.105** mean (range 1.103 to 1.108) | 1.128 | `train/mins_per_100_steps`, 480 logs |
| Peak memory, PyTorch allocator | **13.35 GB** | not logged | `gpu/peak_mem_gb` (constant from epoch 0) |
| GPU memory, nvidia-smi level | 15.08 GB (14.0 GiB), 35% of 40 GB | 14.95 GB | W&B system stats |
| GPU utilisation | median 100% | median 100% | W&B system stats |
| GPU power / energy | median 220 W, **2.0 kWh** | median 239 W, 2.2 kWh | W&B `gpu.0.energyJoules` (7.25 MJ) |
| Host RAM (RSS) | 3.9 GB median, 4.1 GB peak | 4.1 / 4.2 GB | W&B system stats |

- The new loss costs nothing measurable: two (N, 128) x (128, 512) products per step and no covariance matrix. Training was about 2% faster per micro-batch than VICReg.
- Slurm reported `restart 2` for the final launch of job 59670. The run itself started from epoch 0 and ran to epoch 29 in one process (logged `gpu/hours` equals the W&B runtime), so no resume took place during training.
- Evaluation (job 60692) is not included. Feature extraction for the 12,950 train windows took 140 s; the whole job is a few GPU-minutes.

---

## 4. Training dynamics

![Loss terms](pooled_slow_svreg_v2_results/figures/fig1_loss_terms.png)

### Start and end values (train = report-window means every 100 micro-batches)
| Term | Train first log | Train last log | Val epoch 0 | Val minimum | Val epoch 29 |
|---|---|---|---|---|---|
| Total loss | 3.602 | **0.074** | 3.552 | 3.406 (ep 10) | **3.900** |
| repr (prediction) | 0.364 | **0.023** | 0.359 | 0.027 (ep 27) | **0.027** |
| svreg_tok (token floor, max 1.0) | 0.231 | **0.0022** | 0.207 | 0.207 (ep 0) | **0.326** |
| svreg_glob (pooled floor, max 0.25) | 0 (queue empty) | **0.0004** | 0.022 | 0.0046 (ep 29) | **0.0046** |
| slow_loss (ratio, 1 = no slowness) | 1.132 | **0.006** | 1.099 | 1.072 (ep 12) | **1.083** |
| pooled_std | 0.040 | **1.434** | 0.182 | | **0.179** |
| tok_between_std | 0.520 | **1.791** | 0.659 | | **0.454** |

### Phase 1: the floors switch on (epoch 0)
- At the first logged step the encoder output is nearly constant across clips (`pooled_std` 0.040, `svreg_glob` 0 because the queue had not reached 32 rows). By the second log (batch 100) the pooled floor is active at 0.192, close to its 0.25 maximum, and the total loss briefly rises to 4.67.
- Both floors are satisfied within the first epoch: `pooled_std` climbs past 1.0 by the end of epoch 0, `svreg_glob` falls below 0.01 by epoch 1 and `svreg_tok` below 0.03. As with VICReg, prediction loss rises early (0.36 to about 0.83) while embeddings spread out, then decays.
- This is the opposite of the v1 failure, where `pooled_std` peaked early and then decayed toward zero while `svreg_glob` climbed. Here `pooled_std` keeps growing for the whole run (1.04 in epoch 1, 1.43 at the end), and `tok_between_std` grows from 1.05 to 1.79.

### Phase 2: prediction and slowness (epochs 1 to 29)
- Train and val `repr_loss` lie on top of each other for the whole run (0.29 / 0.23 at epoch 1, 0.025 / 0.027 at epoch 29). The predictor does not overfit.
- Train `slow_loss` falls to about 0.006: within a shuffled batch, the squared distance between a clip's context and target slow block is about 0.6% of what two independent clips would give.
- Val `svreg_tok` is flat at about 0.265 from epoch 1 to 10 and then rises to 0.326; val `slow_loss` stays near 1.08 throughout. Both are explained in section 5.

### Per-epoch table (train = mean of 17 logs per epoch; val = end of epoch)
| Ep | train loss | train repr | train tok | train glob | train slow | train pooled_std | val loss | val repr | val tok | val glob | val slow | val pooled_std | val tok_between_std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2.393 | 0.559 | 0.0575 | 0.0579 | 0.242 | 0.378 | 3.552 | 0.359 | 0.207 | 0.0216 | 1.099 | 0.182 | 0.659 |
| 1 | 0.939 | 0.294 | 0.0231 | 0.0103 | 0.037 | 1.044 | 3.817 | 0.233 | 0.264 | 0.0156 | 1.114 | 0.169 | 0.588 |
| 2 | 0.675 | 0.213 | 0.0171 | 0.0060 | 0.034 | 1.096 | 3.643 | 0.159 | 0.265 | 0.0112 | 1.133 | 0.180 | 0.588 |
| 4 | 0.411 | 0.137 | 0.0098 | 0.0028 | 0.019 | 1.116 | 3.542 | 0.150 | 0.263 | 0.0070 | 1.093 | 0.190 | 0.588 |
| 6 | 0.294 | 0.100 | 0.0068 | 0.0020 | 0.013 | 1.102 | 3.451 | 0.084 | 0.266 | 0.0085 | 1.085 | 0.173 | 0.547 |
| 8 | 0.239 | 0.082 | 0.0054 | 0.0016 | 0.010 | 1.071 | 3.469 | 0.074 | 0.267 | 0.0106 | 1.098 | 0.155 | 0.524 |
| 10 | 0.191 | 0.065 | 0.0045 | 0.0013 | 0.008 | 1.108 | **3.406** | 0.052 | 0.266 | 0.0087 | 1.102 | 0.161 | 0.519 |
| 12 | 0.166 | 0.057 | 0.0039 | 0.0010 | 0.008 | 1.131 | 3.574 | 0.052 | 0.286 | 0.0071 | 1.073 | 0.168 | 0.497 |
| 14 | 0.140 | 0.047 | 0.0035 | 0.0008 | 0.007 | 1.147 | 3.575 | 0.043 | 0.288 | 0.0069 | 1.085 | 0.167 | 0.488 |
| 16 | 0.123 | 0.042 | 0.0030 | 0.0007 | 0.006 | 1.247 | 3.580 | 0.038 | 0.290 | 0.0062 | 1.079 | 0.169 | 0.485 |
| 18 | 0.109 | 0.037 | 0.0027 | 0.0005 | 0.006 | 1.278 | 3.751 | 0.034 | 0.308 | 0.0060 | 1.089 | 0.168 | 0.465 |
| 20 | 0.099 | 0.032 | 0.0026 | 0.0005 | 0.007 | 1.304 | 3.832 | 0.032 | 0.317 | 0.0052 | 1.089 | 0.172 | 0.459 |
| 22 | 0.088 | 0.029 | 0.0023 | 0.0004 | 0.006 | 1.368 | 3.869 | 0.034 | 0.321 | 0.0051 | 1.083 | 0.176 | 0.457 |
| 24 | 0.085 | 0.027 | 0.0023 | 0.0004 | 0.007 | 1.399 | 3.842 | 0.032 | 0.319 | 0.0048 | 1.085 | 0.179 | 0.462 |
| 26 | 0.077 | 0.025 | 0.0021 | 0.0004 | 0.006 | 1.426 | 3.910 | 0.027 | 0.326 | 0.0049 | 1.090 | 0.178 | 0.453 |
| 28 | 0.080 | 0.025 | 0.0024 | 0.0004 | 0.007 | 1.399 | 3.903 | 0.027 | 0.326 | 0.0047 | 1.082 | 0.179 | 0.454 |
| 29 | 0.077 | 0.025 | 0.0021 | 0.0004 | 0.006 | 1.435 | 3.900 | 0.027 | 0.326 | 0.0046 | 1.083 | 0.179 | 0.454 |

(Odd epochs after 2 are omitted for space; all values are in the W&B run.) The first logged point of each epoch shows `svreg_glob` = 0 and `glob_rows` = 16 because the queue is reset around validation; this is expected and not instability (see the sawtooth in the bottom-right panel of Figure 1).

---

## 5. The val loss rise and the train/val gap

### What rises
Between epoch 10 (val loss 3.406, the minimum) and epoch 29 (3.900) the weighted val terms change by:

| Term | Epoch 10 | Epoch 29 | Weighted change |
|---|---|---|---|
| 10 · svreg_tok | 2.664 | 3.258 | **+0.594** |
| 2 · repr_loss | 0.104 | 0.054 | -0.050 |
| 10 · svreg_glob | 0.087 | 0.046 | -0.041 |
| 0.5 · slow_loss | 0.551 | 0.542 | -0.010 |
| Total | 3.406 | 3.900 | **+0.494** |

The token floor accounts for more than the whole rise; every other val term improves. The prediction loss in particular keeps falling, so the predictor is not overfitting, and val `svreg_glob` (estimated on about 490 queued rows from many val trajectories) keeps falling, so the val pooled features are not collapsing.

![Val loss by term](pooled_slow_svreg_v2_results/figures/fig3_val_loss_by_term.png)

### Why the token floor rises on val but not on train
The two hypotheses in the explainer were checked against the code and the evaluation features.

1. **Train noise versus clean val: ruled out.** The val loader is built from `cfg.train`, so it also adds Gaussian noise with std 1.0. Train and val diagnostics are both measured on noisy inputs.
2. **Unshuffled val batches: confirmed, and it explains the gap quantitatively.** `get_val_dataloader` uses `shuffle=False`, so each val micro-batch holds 8 consecutive stride-1 windows of one trajectory. `pooled_std`, `tok_between_std`, `svreg_tok` and `slow_loss` all measure spread between the clips of one micro-batch, so on val they measure variation *within* a trajectory over about 11 frames, while on train they measure variation *across* the whole dataset.

The clean evaluation features (final checkpoint, no input noise) reproduce both logged values once batch composition is matched:

| Mean per-channel std of pooled features over 8 windows | Pooled Slow SVReg v2 | VICReg |
|---|---|---|
| 8 random val windows (like a shuffled train batch) | **1.36** | 0.045 |
| 8 consecutive val windows of one trajectory (like a val batch) | **0.13** | 0.012 |
| Logged during training: train / val `pooled_std` at epoch 29 | 1.43 / 0.18 | not logged |

The 8x gap is a property of batch composition, not a generalisation failure. The remaining difference (0.18 versus 0.13) is consistent with the input noise that the training-time val pass includes and the evaluation pass does not.

![Spread diagnostics](pooled_slow_svreg_v2_results/figures/fig2_spread_diagnostics.png)

### Why the val token floor gets *worse* over training
The objective rewards features that are constant along a trajectory (the slowness term, and the fact that α and ζ are constant per trajectory). In the final features, **89% of pooled variance is between trajectories** (90% on val, 87% on test), against 59% for VICReg. As within-trajectory variation shrinks, the spread *inside* an unshuffled val batch shrinks with it: val `tok_between_std` falls steadily from 0.66 (epoch 0) to 0.52 (epoch 10) to 0.45 (epoch 29) while the train value rises from 1.05 to 1.79. Below the floor γ = 1, smaller spread means a larger hinge penalty, so val `svreg_tok` rises. In other words, the val loss rises because the encoder becomes better at the intended invariance, and the val metric penalises exactly that invariance.

The same argument explains val `slow_loss` ≈ 1.08: its denominator is the within-batch variance of the slow block, which on val is also within one trajectory, so the ratio compares adjacent windows with other windows of the same trajectory and carries no information about slowness across the dataset.

Caveat: the per-epoch trend is inferred from the logged val curves; only the epoch 29 checkpoint was probed. Section 9 lists the direct check.

---

## 6. Evaluation

### Protocol
- Frozen encoder from the final checkpoint `ConvEncoder_29.pth` (no val-based checkpoint selection). Features: (128, 14, 14) mean-pooled to 128-d, no input noise, fp32. Labels α and ζ z-scored with train statistics (α mean -3.02, std 1.45; ζ mean 9.02, std 5.21).
- **Official (score.py protocol)**: StandardScaler on features and labels; Ridge with λ ∈ {1e-3, 1e-2, 0.1, 1, 10, 100} and kNN (Euclidean, uniform) with k ∈ {5, 10, 20, 50}, each selected on val, test evaluated once.
- **eval_probe.py (secondary)**: SGD linear head (lr {1e-3, 1e-2} x wd {0, 1e-4, 1e-3, 1e-2, 0.1}, 100 epochs) and a 56-setting kNN grid.

### Results, score.py protocol
| Probe | Split | α | ζ | Mean | Selected |
|---|---|---|---|---|---|
| Ridge | train | 0.020 | 0.376 | 0.198 | λ = 0.001 |
| Ridge | val | 0.011 | 0.393 | **0.202** | |
| Ridge | **test** | **0.028** | **0.378** | **0.203** | |
| kNN | val | 0.013 | 0.489 | **0.251** | k = 10 |
| kNN | **test** | **0.009** | **0.586** | **0.297** | |
| Train mean | val / test | | | 0.815 / 0.861 | |

Val grids (mean MSE):

| λ | 0.001 | 0.01 | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|---|---|
| Pooled Slow SVReg v2 | **0.202** | 0.205 | 0.217 | 0.230 | 0.247 | 0.269 |
| VICReg | 0.259 | 0.259 | 0.259 | **0.259** | 0.259 | 0.270 |

| k | 5 | 10 | 20 | 50 |
|---|---|---|---|---|
| Pooled Slow SVReg v2 | 0.262 | **0.251** | 0.258 | 0.277 |
| VICReg | 0.250 | **0.241** | 0.251 | 0.273 |

The ridge error falls monotonically as λ shrinks and the selected value sits at the edge of the grid. Useful information about ζ therefore sits in low-variance directions that only a weakly regularised linear model exploits. VICReg's ridge curve is flat. This also explains why kNN does worse on ζ: Euclidean distance on standardised features is dominated by the few high-variance directions, which mostly encode α.

### Results, eval_probe.py (not official)
| Probe | Val | Test | Selected | VICReg val / test |
|---|---|---|---|---|
| SGD linear | 0.259 | 0.284 | lr 1e-2, wd 0 | 0.262 / 0.270 |
| kNN | 0.242 | 0.276 | k 20, cosine, distance | 0.227 / 0.338 |
| SGD linear, averaged per trajectory | 0.179 | 0.194 | | / 0.168 |
| kNN, averaged per trajectory | 0.143 | 0.162 | | / 0.147 |

The SGD linear head is much worse than closed-form ridge for this run (test 0.284 against 0.203), while for VICReg the two agree (0.270 against 0.271). The standardised features have a condition number of about 1e9 (VICReg: about 1e5), so 100 epochs of SGD do not reach the least-squares solution. The eval_probe linear number therefore understates this encoder, and the score.py number should be reported.

---

## 7. Feature diagnostics

| Diagnostic (pooled features) | Pooled Slow SVReg v2 | VICReg |
|---|---|---|
| RankMe, train / val / test (entropy of singular values) | **4.8 / 4.7 / 5.0** of 128 | 31.7 / 34.3 / 30.7 |
| Variance in top 1 / top 2 PCs (train) | 77% / 94% | 82% / 91% |
| PCs for 90% / 99% of variance (train) | 2 / **4** | 2 / 19 |
| Dead dimensions (std < 1e-3) | 0 / 128 | 0 / 128 |
| Per-channel std, min / median / max | 0.11 / 1.00 / 10.5 | 0.017 / 0.053 / 0.167 |
| Condition number of standardised features | 9e8 | 1.2e5 |
| Between-trajectory share of variance, train / val / test | **89% / 90% / 87%** | 59% / 49% / 62% |
| Between-trajectory share, slow block (last 16 channels) / other 112, train | **96%** / 87% | 59% / 59% |

![Feature spectrum](pooled_slow_svreg_v2_results/figures/fig5_feature_spectrum.png)

- **The slowness term does what it was designed for.** The 16 slow channels carry 96% between-trajectory variance (VICReg has no such structure: 59% in every block), and the representation as a whole is far more trajectory-level than VICReg's. This is the most direct explanation for the better linear probe, since α and ζ are trajectory constants.
- **Dimensional concentration is stronger than in VICReg.** Beyond the fourth principal component the variance fraction drops below 1e-4 and decays to about 1e-9 (Figure 5, left). VICReg's tail stays above 1e-5 for all 128 components.
- **Why the pooled floor allows this.** For a random unit direction $u$ in $\mathbb{R}^{128}$, the pooled variance along $u$ is
$$
\operatorname{Var}(u^\top p) = \sum_{i} \lambda_i (u^\top e_i)^2, \qquad \mathbb{E}\big[\operatorname{Var}(u^\top p)\big] = \frac{\operatorname{tr}\Sigma}{128}.
$$
The train features have $\operatorname{tr}\Sigma = 625$, with the top four eigenvalues 482, 109, 23 and 8.8. A random direction therefore has a typical std of $\sqrt{625/128} \approx 2.2$ (empirical median over 4,096 directions: 1.76), and 98% of random directions clear the γ = 0.5 floor from the top few components alone. An isotropic sliced floor is satisfied by a few very large directions and puts no pressure on the rest of the spectrum. This is the weakness noted when the candidate criteria were ranked; a scale-normalised or hardest-direction floor addresses it directly.
- The concentration has not cost probe accuracy so far (linear val and test agree), but it makes the linear result depend on low-variance directions (section 6), which is fragile and hurts kNN.

---

## 8. Side-by-side with VICReg

| | VICReg | Pooled Slow SVReg v2 |
|---|---|---|
| Anti-collapse term | 40·std + 2·cov on tokens | 10·token floor + 10·pooled floor + 0.5·slowness |
| Commit | `832af2d` | `830c1bb` |
| **score.py receipt** | `file 118ebfd61b11`, score.py `da90da7af110` | `file fc5aa59ee40f`, score.py `da90da7af110` |
| **score.py linear, val / test** | 0.259 / 0.2708 | **0.202 / 0.2027** |
| Linear test α / ζ | 0.098 / 0.444 | **0.028 / 0.378** |
| **score.py kNN, val / test** | **0.241** / 0.3073 | 0.251 / **0.2973** |
| kNN test α / ζ | 0.124 / **0.491** | **0.009** / 0.586 |
| eval_probe linear / kNN test | 0.270 / 0.338 | 0.284 / 0.276 |
| RankMe (train) | **31.7** | 4.8 |
| PCs for 99% variance | **19** | 4 |
| Between-trajectory variance share | 59% | **89%** |
| Final val loss behaviour | falls to 3.35 (cov hump at epochs 3 to 12) | minimum 3.41 at epoch 10, then 3.90 (token-floor artefact) |
| Training time / GPU-hours | 9 h 38 min / about 9.6 | **9 h 27 min / 9.45** |
| Peak memory | 14.95 GB (nvidia-smi) | 13.35 GB PyTorch, 15.08 GB nvidia-smi |
| Energy | 2.2 kWh | 2.0 kWh |

Both runs used the same data, model, optimiser, schedule (including the warmup bug), seed and evaluation features format, so the difference in probe results is attributable to the anti-collapse term. The VICReg val curves were also measured on unshuffled, noisy val batches, so its val covariance hump may be partly the same kind of artefact.

---

## 9. Interpretation and next steps

### Interpretation
1. **v2 fixes the v1 collapse on the real data.** The pooled spread grows throughout training, both floors are met within the first epoch, and no dimension is dead.
2. **The objective produces trajectory-level features, and that is what improves the linear probe.** 89% of pooled variance is between trajectories, and the dedicated slow block reaches 96%. Linear test MSE improves by 25% over VICReg, with α nearly solved and ζ improved by 15%. ζ remains the bottleneck for both methods.
3. **The val loss rise is not a reason to stop at epoch 10.** It is driven entirely by the token floor measured on single-trajectory val batches, it moves in the direction the slowness term asks for, and every term that is comparable between train and val (prediction loss, pooled floor on 490 rows) keeps improving.
4. **The weak points are the spectrum and kNN.** The pooled features are effectively 4-dimensional and very anisotropic. kNN cannot use the low-variance directions that carry ζ, so it only ties with VICReg.

### Next steps
1. **Probe an earlier checkpoint on val** (`ConvEncoder_9.pth` or `ConvEncoder_11.pth`) to confirm directly that the post-epoch-10 val loss rise does not cost probe accuracy. Selection must use val only.
2. **Make val diagnostics comparable to train**: shuffle the val loader with a fixed generator (seed 42), or report val spread metrics from the queued rows. This affects every team member's val curves, so it is worth agreeing on team-wide.
3. **Address the spectrum**: try a scale-normalised or hardest-direction pooled floor, or a higher `gamma_glob` relative to the feature scale, and compare RankMe, kNN and linear on the same seed. A `lam_glob` / `gamma_glob` sweep under new run names is the cheaper first step.
4. **Ablate the slowness term** (`beta` = 0) to measure how much of the linear gain comes from it versus the pooled floor.
5. Additional seeds once a configuration is chosen; the comparison above is a single seed per method.

---

## 10. Caveats

- Single seed (42), single run, final-epoch checkpoint.
- LR warmup and grad-accumulation bugs present, as in all team baselines.
- cuDNN is not deterministic, so a rerun with seed 42 can differ slightly.
- Training-time val metrics are measured on unshuffled batches with input noise and are not comparable to train metrics (section 5).

