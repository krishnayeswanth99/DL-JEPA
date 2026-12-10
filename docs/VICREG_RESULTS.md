# VICReg baseline: training and evaluation results

**Run:** `active_matter-4frames-cnn-jepa-vicreg` · Slurm job 55824 · W&B run `kjv8rbdz` (offline, synced later)
**Owner:** Jett · **Trained:** 2026-12-03 21:29 to 2026-12-04 07:08 (US Eastern) · **Seed:** 42

---

## 1. Headline

| Metric (test set, z-scored labels, lower is better) | α (alpha) | ζ (zeta) | **Mean** |
|---|---|---|---|
| Predict train mean (no model) | 0.747 | 0.975 | **0.861** |
| **Linear probe** (frozen encoder, mean-pooled) | 0.097 | 0.443 | **0.270** |
| **kNN regression** (k=10, cosine, distance-weighted) | 0.218 | 0.457 | **0.338** |

- The encoder clearly learned useful physical information: the linear probe cuts error by 69% compared with predicting the mean.
- α is easy (linear MSE 0.097), ζ is the bottleneck (0.443), and ζ is what drives the overall score.
- No representation collapse: the variance term sat near zero for the whole run and no feature dimension is dead. There is strong *partial dimensional* collapse in the pooled features, though (one direction holds 82% of the variance; see section 5).

**Official score (score.py receipt, 2026-12-06).** The table above uses `eval_probe.py` (SGD linear head, cosine kNN selected from a 56-setting grid). The course scorer `score.py` (`/scratch/$USER/eval/score.py`, unmodified) gives the official numbers, which should be used when comparing methods:

| score.py, test | α | ζ | Mean | Selected |
|---|---|---|---|---|
| Linear (ridge) | 0.0981 | 0.4435 | **0.2708** | λ = 1 |
| kNN (Euclidean, uniform) | 0.1238 | 0.4908 | **0.3073** | k = 10 |

```text
receipt vicreg.npz  file 118ebfd61b11  score.py da90da7af110  F 4  d 128  linear 0.2708  kNN 0.3073
```

The linear number agrees with `eval_probe.py` (0.271 against 0.270). The kNN number is lower (0.307 against 0.338) because score.py's fixed Euclidean, uniform kNN generalises better from val to test than the cosine, distance-weighted setting `eval_probe.py` selected. Val under score.py: linear 0.259, kNN 0.241. Comparison with Pooled Slow SVReg v2 (receipt linear 0.2027, kNN 0.2973, same score.py hash): `POOLED_SLOW_SVREG_V2_RESULTS.md`.

![Test MSE](figures/fig3_eval_test_mse.png)

---

## 2. Setup

### Code
- Team repo `DL-JEPA` (github.com/krishnayeswanth99/DL-JEPA), commit `832af2df1efa8dc7bea38e7c68870264928b8ed5` per W&B metadata.
- Baseline unchanged except checkpoint/resume (`last.pt` every epoch, stable run dir) and a global seed of 42 (`checkpoint_changes`). The known LR-warmup and grad-accumulation bugs were deliberately **not** fixed, to match teammates' runs (see section 7).
- Command: `python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml train.run_name=vicreg`

### Data
- The Well `active_matter`, 11 channels, frames resized 256 to 224 (bilinear).
- 4-frame context windows, stride 1, target = next 4 frames (offset 1). Train noise: Gaussian, std 1.0, added to inputs.
- Windows: **12,950 train** (175 trajectories, 1,618 batches of 8), **1,776 val** (24 traj), **1,924 test** (26 traj).

### Model
| Part | Details | Params |
|---|---|---|
| Encoder | `ConvEncoder`, dims [16, 32, 64, 128, 128], res blocks [3, 3, 3, 9, 3], output (B, 128, 14, 14) | **2,056,304** |
| Predictor | 2D conv, 128 to 256 to 128 on the 14x14 grid | 801,664 |
| Total | | 2.86M (well under the 100M limit) |

There is no EMA target encoder and no stop-gradient: one shared encoder embeds context and target, and VICReg variance/covariance terms are applied to the predicted and target embeddings, treating each of the B·14·14 spatial tokens as a sample.

### Optimisation (`train_activematter_fall26.yaml`)
| Setting | Value |
|---|---|
| Loss | VICReg: `2·repr + 40·std + 2·cov` (sim/std/cov = 2/40/2) |
| Epochs | 30 |
| Micro-batch / target global batch | 8 / 256, via 32 grad-accumulation steps |
| Optimizer updates | 1,517 scheduled (about 51 per epoch) |
| LR | 1e-3, cosine to 1e-6; config asks for 2 warmup epochs but the log shows `warmup_steps 0` |
| Weight decay | 0.05 |
| Hardware | 1x NVIDIA A100-SXM4-40GB, partition `c12m85-a100-1`, node b-19-76, 10 CPUs, account `ds_ga_1008_002-2026fa` |
| Software | Python 3.11.18, W&B 0.31.3, CUDA 13.3 driver |

---

## 3. Compute

| Item | Value | Source |
|---|---|---|
| Wall-clock training time | **9 h 38 min** (34,704 s), no restarts or requeues | W&B `_runtime`, tqdm `9:38:24`, `restart 0` in log |
| Time per epoch | about 19.3 min (1,156 s) | tqdm |
| Minutes per 100 micro-batches | **1.128** mean (median 1.127, range 1.123 to 1.200) | `train/mins_per_100_steps` (480 logs) |
| GPU memory in use (nvidia-smi level) | **13.9 GiB** (14.95 GB) of 40 GB, about 35% | W&B system stats |
| GPU utilisation | median 100% | W&B system stats |
| GPU power / energy | median 239 W, about **2.2 kWh** in total | W&B system stats |
| Host RAM (process RSS) | about 4.1 GB median, 4.2 GB peak | W&B system stats |
| GPU-hours | about 9.6 A100-hours (training only, eval not included) | |

Note: the PyTorch-level peak memory (`gpu/peak_mem_gb`) was not logged, because the logging changes weren't in this run. The nvidia-smi number above includes allocator cache, so it is an upper bound on what the model needs. The A100 is only about one third full, so batch size could go up.

---

## 4. Training dynamics

![Loss curves](figures/fig1_loss_curves.png)

### Start and end values
| Term | Train first log (batch 0) | Train peak | Train last log | Val epoch 0 | Val peak | Val epoch 29 |
|---|---|---|---|---|---|---|
| Total loss | 26.66 | 26.66 (batch 0) | **2.148** | 7.169 | 7.169 (ep 0) | **3.348** |
| repr (prediction) | 0.364 | 2.042 (epoch 1) | **0.112** | 2.010 | 2.026 (ep 1) | **0.107** |
| std (variance hinge) | 0.644 | 0.644 (batch 0) | **0.0037** | 0.0161 | 0.0216 (ep 10) | **0.0075** |
| cov (covariance) | 0.087 | 2.398 (epoch 0) | **0.887** | 1.253 | 2.040 (ep 7) | **1.416** |

The total loss is exactly `2·repr + 40·std + 2·cov` (for example, the final train log is 2·0.112 + 40·0.0037 + 2·0.887 = 2.148). By the end, **the covariance term makes up about 83% of the total loss**, and the prediction term about 10%.

### Phase 1: variance is satisfied immediately (first ~35 optimizer updates)
![Early training](figures/fig2_early_training.png)

- The std term is weighted 40x, so the optimiser satisfies it first: it drops from 0.64 to below 0.1 by batch 800 (25 updates), below 0.02 by batch 1,400 (about 44 updates, still in epoch 0) and below 0.01 by epoch 4. After that it stays at 0.004 to 0.01 for the rest of training.
- While embeddings are pushed out to unit variance, the prediction loss **rises** from 0.36 to about 2.0, because the targets suddenly become much more spread out and harder to predict. Covariance spikes to 2.4 at the same moment and then relaxes to about 0.9.
- The first logged value of the total loss (26.7) is dominated by 40 x std = 25.8.

### Phase 2: learning to predict (epochs 1 to 30)
- With variance held, repr decays steadily: 2.03 (epoch 1) to 1.00 (epoch 7) to 0.50 (epoch 11) to 0.20 (epoch 18) to **0.11** (epoch 29). Train and val repr curves lie on top of each other, so the predictor isn't overfitting.
- Train cov creeps up to about 1.07 around epochs 7 to 10, then slowly declines to 0.89 as the LR anneals.
- **Val cov behaves differently from train**: it falls to 0.89 at epoch 1, then rises to a peak of **2.04 at epoch 7** (still about 1.9 at epoch 12) before decaying to 1.42. The val total loss therefore stalls around 6.0 to 6.1 between epochs 2 and 7, and only falls once val cov turns down. This train-val gap in cov (0.89 vs 1.42 at the end) is the main generalisation gap in the loss. Val windows come from different (α, ζ) settings, so the off-diagonal feature correlations learned on train don't fully transfer.
- The curves are still sloping down at epoch 29 (val loss 3.36 at epoch 28, 3.35 at epoch 29), but the cosine LR is already at 1e-6, so more epochs at the same schedule would mainly help if the schedule were stretched too.

### Per-epoch table (train = mean of 17 logs per epoch; val = end of epoch)
| Ep | train loss | train repr | train std | train cov | val loss | val repr | val std | val cov | LR at end |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 14.084 | 1.408 | 0.2083 | 1.468 | 7.169 | 2.010 | 0.0161 | 1.253 | 9.97e-4 |
| 1 | 6.529 | 2.033 | 0.0123 | 0.986 | 6.273 | 2.026 | 0.0109 | 0.891 | 9.89e-4 |
| 2 | 6.142 | 1.964 | 0.0110 | 0.887 | 6.185 | 1.891 | 0.0106 | 0.989 | 9.75e-4 |
| 3 | 5.819 | 1.762 | 0.0107 | 0.934 | 6.101 | 1.626 | 0.0125 | 1.175 | 9.56e-4 |
| 4 | 5.413 | 1.523 | 0.0102 | 0.978 | 6.080 | 1.401 | 0.0110 | 1.419 | 9.32e-4 |
| 5 | 5.053 | 1.314 | 0.0097 | 1.018 | 6.099 | 1.225 | 0.0090 | 1.646 | 9.04e-4 |
| 6 | 4.687 | 1.118 | 0.0090 | 1.045 | 5.999 | 1.005 | 0.0118 | 1.758 | 8.70e-4 |
| 7 | 4.322 | 0.924 | 0.0086 | 1.064 | 6.115 | 0.835 | 0.0091 | 2.040 | 8.33e-4 |
| 8 | 4.002 | 0.776 | 0.0079 | 1.068 | 5.807 | 0.667 | 0.0147 | 1.944 | 7.91e-4 |
| 9 | 3.723 | 0.653 | 0.0075 | 1.058 | 5.647 | 0.559 | 0.0139 | 1.987 | 7.47e-4 |
| 10 | 3.473 | 0.546 | 0.0073 | 1.045 | 5.497 | 0.482 | 0.0216 | 1.835 | 7.00e-4 |
| 12 | 3.147 | 0.413 | 0.0067 | 1.025 | 5.041 | 0.361 | 0.0132 | 1.896 | 5.99e-4 |
| 14 | 2.845 | 0.314 | 0.0057 | 0.994 | 4.700 | 0.272 | 0.0154 | 1.769 | 4.94e-4 |
| 16 | 2.649 | 0.250 | 0.0053 | 0.969 | 4.518 | 0.227 | 0.0088 | 1.857 | 3.90e-4 |
| 18 | 2.508 | 0.204 | 0.0050 | 0.949 | 4.171 | 0.183 | 0.0091 | 1.721 | 2.90e-4 |
| 20 | 2.395 | 0.169 | 0.0046 | 0.937 | 3.941 | 0.157 | 0.0085 | 1.643 | 2.00e-4 |
| 22 | 2.297 | 0.144 | 0.0046 | 0.913 | 3.697 | 0.132 | 0.0078 | 1.561 | 1.23e-4 |
| 24 | 2.221 | 0.126 | 0.0041 | 0.902 | 3.513 | 0.118 | 0.0077 | 1.484 | 6.25e-5 |
| 26 | 2.177 | 0.117 | 0.0040 | 0.891 | 3.389 | 0.109 | 0.0079 | 1.428 | 2.19e-5 |
| 28 | 2.155 | 0.114 | 0.0039 | 0.885 | 3.361 | 0.107 | 0.0075 | 1.424 | 2.55e-6 |
| 29 | 2.166 | 0.112 | 0.0042 | 0.887 | 3.348 | 0.107 | 0.0075 | 1.416 | 1.00e-6 |

(Odd epochs after 10 are omitted for space; all 30 val values are in the W&B run.) The x/y split shows the two sides are symmetric at the end: train std_x/std_y = 0.0018/0.0019, cov_x/cov_y = 0.439/0.448.

![LR schedule](figures/fig6_lr_schedule.png)

---

## 5. Evaluation

### Protocol (`eval_probe.py`, seed 42)
- Frozen encoder from the final checkpoint `ConvEncoder_29.pth` (epoch 29; no val-based checkpoint selection was done, so the last epoch was used).
- Features: encoder output (128, 14, 14), **mean-pooled** to a 128-d vector. No input noise at eval, fp32.
- Labels: α and ζ, **z-scored with train statistics** (α mean −3.02, std 1.45; ζ mean 9.02, std 5.21). Features are standardised for the probes.
- **Linear probe**: single linear layer, 100 epochs, batch 256, grid over lr {1e-3, 1e-2} x wd {0, 1e-4, 1e-3, 1e-2, 0.1}. Selected on val: **lr 1e-2, wd 0**.
- **kNN regression**: k in {1, 5, 10, 20, 50, 100, 200} x {cosine, euclidean} x {uniform, distance}. Selected on val: **k = 10, cosine, distance-weighted**.
- Test was evaluated once, with the val-selected settings.

### Results
| Probe | Split | α | ζ | Mean |
|---|---|---|---|---|
| Linear | train | 0.112 | 0.417 | 0.264 |
| Linear | val | 0.089 | 0.435 | **0.262** |
| Linear | **test** | **0.097** | **0.443** | **0.270** |
| kNN | val | 0.161 | 0.294 | **0.227** |
| kNN | **test** | **0.218** | **0.457** | **0.338** |
| Train mean | val | 0.772 | 0.859 | 0.815 |
| Train mean | test | 0.747 | 0.975 | 0.861 |
| Closed-form ridge (sanity, λ = 10) | val | | | 0.259 |

Diagnostics (not official numbers): if predictions are averaged over all windows of a trajectory, linear test drops to **0.168** (α 0.028, ζ 0.308) and kNN test to 0.147. The per-window number is the official metric.

![kNN sweep](figures/fig4_knn_val_sweep.png)

### Collapse diagnostics (pooled train features)
| Diagnostic | Value |
|---|---|
| RankMe (Garrido et al., singular values of centred features) | **31.7 / 128** (val 34.3, test 30.7, computed from the .npz files) |
| Dead dimensions (std < 1e-3) | **0 / 128** |
| Per-dim std of pooled features | min 0.017, median 0.053, max 0.167 |
| Variance in top principal component | **82%** (top 2: 91%, top 19: 99%) |

![Feature spectrum](figures/fig5_feature_spectrum.png)

---

## 6. Interpretation

1. **Training was healthy and there was no complete collapse.** The variance hinge was satisfied within the first epoch and stayed there, no dimension is dead, and train/val prediction losses track each other closely.
2. **Partial dimensional collapse after pooling.** VICReg decorrelates *tokens* (each spatial position is a sample), but after mean-pooling over the 14x14 grid one direction carries 82% of the variance. RankMe is 31.7, which looks moderate only because it uses singular values (square roots of the variances), so it is less sensitive to a dominant direction. The covariance term never got close to zero either (0.89 train, 1.42 val), so the token-level features remain fairly correlated. This is exactly the kind of weakness a different anti-collapse term (SVReg, SIGReg) could address.
3. **ζ is the bottleneck.** α is close to linearly decodable (0.097), but ζ is barely halved compared with the mean baseline (0.975 to 0.443). Averaging over a trajectory helps α a lot (0.097 to 0.028) and ζ only a little (0.443 to 0.308), which suggests the 4-frame window simply doesn't contain enough information about ζ, rather than the probe being noisy. Longer context (16 frames) is the obvious lever.
4. **kNN has a large val-to-test gap (0.227 to 0.338), and the linear probe doesn't (0.262 to 0.270).** With only 24 val and 26 test trajectories, kNN is sensitive to which (α, ζ) combinations happen to appear in each split. The cosine-metric choice is part of it: on val, euclidean kNN is much better on α (0.083 vs 0.161) and cosine wins only through ζ. Selection on val with 24 trajectories is noisy, so the linear probe is the more reliable headline number.
5. **The val covariance hump (epochs 3 to 12)** shows that early in training the decorrelation learned on train didn't transfer to unseen parameter settings. It recovered as LR decayed, but it remains the largest train-val gap.

---

## 7. Comparison with prior work

| Source | Frames | Linear (α / ζ / mean) | kNN mean |
|---|---|---|---|
| **This run (VICReg baseline)** | 4 | 0.097 / 0.443 / **0.270** | **0.338** |
| Prior course project "Physics-Aware Representation Learning", VICReg baseline ([project page](https://saltfish-len.github.io/Physics-Aware-Project-Page/)) | 16 | 0.059 / 0.460 / **0.259** | **0.325** |
| Qu et al. (2026), baseline paper | 16 | 0.079 (attentive probe) | n/a |

- The prior course project uses the same frozen, z-scored linear + kNN protocol, so it is the closest comparison. We land within about 0.01 (linear) and 0.013 (kNN) of it despite using a **quarter of the frames**. Our ζ is actually slightly better (0.443 vs 0.460); their advantage comes from α. That project is a non-peer-reviewed student page, so treat it as a sanity check, not a target.
- Qu et al.'s 0.079 uses an attentive probe, which the brief does not allow, so it is not comparable.

---

## 8. Caveats and known issues in this run

- **No LR warmup was applied.** The config sets 2 warmup epochs, but the log shows `using cosine scheduler ... warmup_steps 0` and the logged LR is 1e-3 from step 0. This is the known baseline bug, left in on purpose to match teammates.
- **Grad-accumulation off-by-one**: the baseline's `i % grad_accum_steps == 0` condition makes the first optimizer step after one micro-batch instead of 32. Effect is small, and it is also left in to match teammates.
- Single seed (42), single run. There are no error bars yet.
- Final-epoch checkpoint was used for eval; no checkpoint selection on val.
- `gpu/peak_mem_gb` wasn't logged (only nvidia-smi level memory is available).
- Train noise std 1.0 vs no noise at eval: this is a team decision that is still open.

---

## 9. Next steps

1. **Run the other baselines on the identical config and seed**: SIGReg and no anti-collapse term (to show that the term is needed at all), then **SVReg** as our method. Report the same table, including RankMe and top-PC variance, which are good at telling these apart.
2. **Covariance weight sweep** (cov_coeff 2 → 1, 5, 10): cov ends up at 83% of the loss but is still far from zero, and val cov is the main gap.
3. **Longer training with a stretched cosine schedule** (for example 60 epochs): the curves are still going down when LR hits its floor.
4. **16-frame context** to target the ζ bottleneck, and for an apples-to-apples comparison with the prior project (be careful: about 4x data-loading and compute per window).
5. Apply the warmup and grad-accumulation fixes team-wide in one go, so that all runs stay comparable.
6. Add more seeds once the methods are chosen, and consider val-based checkpoint selection (save every 2 epochs is already on).

---

## Files

| File | What it is |
|---|---|
| `jepa-55824.out` | Slurm stdout (config dump, per-epoch val loss, timing) |
| `wandb/offline-run-20261203_212935-kjv8rbdz/` | W&B run: history (510 train logs, 30 val logs), system stats, config, metadata |
| `active_matter-4frames-cnn-jepa-vicreg/results.json` | All probe numbers, grids, and diagnostics |
| `active_matter-4frames-cnn-jepa-vicreg/{train,val,test}.npz` | Pooled 128-d features, labels, trajectory ids |
| `vicreg_results/figures/*.png` | Figures in this report |
| `/scratch/$USER/fall26/eval/active_matter-4frames-cnn-jepa-vicreg/vicreg.npz` (cluster) | score.py input; receipt `file 118ebfd61b11` |
