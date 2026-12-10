# Pooled Slow SVReg v3 ("band"): changes from v2, training and evaluation results

**Run:** `active_matter-4frames-cnn-jepa-pooled-slow-svreg-v3` · Slurm jobs 64877 (epochs 0 to 8) and 69680 (resumed, epochs 9 to 29) for training, job 71969 for evaluation · W&B offline runs `20261207_235451` and `20261210_041114`
**Commit:** `bd4ca0d` · **Trained:** 2026-12-07 to 2026-12-10 · **Seed:** 42

---

## 1. Headline

Official protocol: `score.py --test` (z-scored features and labels, Ridge with λ selected on val, kNN with k selected on val, all stride-1 windows). Lower is better.

| Test MSE (z-scored labels) | α (alpha) | ζ (zeta) | **Mean** | v2 mean | VICReg mean | Change vs v2 | Change vs VICReg |
|---|---|---|---|---|---|---|---|
| Predict train mean (no model) | 0.747 | 0.975 | 0.861 | 0.861 | 0.861 | | |
| **Linear (ridge, λ = 0.001)** | 0.0341 | **0.2714** | **0.1528** | 0.2027 | 0.2708 | **-25%** | **-44%** |
| **kNN (k = 10)** | 0.0263 | **0.4431** | **0.2347** | 0.2973 | 0.3073 | **-21%** | **-24%** |

| Val MSE | Linear | kNN |
|---|---|---|
| **Pooled Slow SVReg v3** | **0.148** | **0.199** |
| Pooled Slow SVReg v2 | 0.202 | 0.251 |
| VICReg | 0.259 | 0.241 |

- **v3 is the best of the three runs on both probes, on val and on test.** The linear probe improves by another 25% over v2 and is 44% better than VICReg. kNN, which v2 only tied with VICReg, is now 24% better than VICReg.
- **The gain is all in ζ.** Linear ζ drops from 0.378 (v2) and 0.444 (VICReg) to 0.271; kNN ζ drops from 0.586 (v2) and 0.491 (VICReg) to 0.443. α gets slightly worse than v2 (linear 0.034 vs 0.028, kNN 0.026 vs 0.009) but stays far better than VICReg (0.098 / 0.124).
- **The band did what it was designed for.** The pooled features now spread over about 6 to 9 directions instead of 2 to 4 (RankMe 11.2 vs 4.8, top direction 27% of the variance vs 77%), and the slow block holds several directions instead of one (slow-block RankMe 9.1 vs 2.3), two of which carry ζ.
- **Training cost:** prediction loss ends about 25% higher than v2 and slowness about 7x weaker, which costs a little α but no overall accuracy. Compute is unchanged (9.61 A100-hours, 13.36 GB peak memory).

**Official receipt** (`pooled-slow-svreg-v3.txt`, same score.py hash `da90da7af110` as the v2 and VICReg receipts, so the three are directly comparable):

```text
MSE on test
file                      F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
pooled-slow-svreg-v3.npz  4    0.0341    0.2714  0.1528  0.001  0.0263  0.4431  0.2347  10

receipt pooled-slow-svreg-v3.npz  file 4df99cee9399  score.py da90da7af110  F 4  d 128  linear 0.1528  kNN 0.2347
```

For reference, the earlier receipts:

```text
receipt pooled-slow-svreg-v2.npz  file fc5aa59ee40f  score.py da90da7af110  F 4  d 128  linear 0.2027  kNN 0.2973
receipt vicreg.npz                file 118ebfd61b11  score.py da90da7af110  F 4  d 128  linear 0.2708  kNN 0.3073
```

The receipt was cross-checked three ways: the `score_protocol` block written by `eval_probe.py` in job 71969, the val and test tables printed by score.py in the same job, and a local re-run of the unmodified score.py probe functions on the same `.npz` (`scripts/eval_analysis.py`). All three agree to the fourth decimal. The same local re-run reproduces the v2 and VICReg receipts exactly.

![Test MSE, v3 vs v2 vs VICReg](pooled_slow_svreg_v3_results/figures/fig5_test_mse.png)

---

## 2. Changes from v2

v3 keeps everything from v2 (data, model, optimiser, schedule, seed, token floor, pooled floor, slowness term) and adds a **relative band** on the pooled features, plus a wider slow block.

### Why
The v2 analysis found two problems:

1. **The pooled features were dominated by a few very large directions** (99% of the variance in 4 principal components, RankMe 4.8). v2's pooled floor is an absolute threshold (every random direction must have std above 0.5). Once one direction is very large, almost every random direction clears the threshold through it, so the floor puts no pressure on the rest of the spectrum.
2. **ζ was spread thinly over many tiny directions** (`v3_band/checks/CHECKS_RESULTS.md`). The 4 directions holding 99% of the variance gave val ζ MSE 0.75; using all 128 gave 0.39. Ridge needed λ = 0.001 to use those tiny directions, and kNN could not use them at all. The v2 slow block (last 16 channels) was effectively one direction (95% of its variance), and that direction encoded α.

v3 adds a term that compares each direction with the average direction, so a single dominant direction is penalised regardless of the overall scale.

### The relative band
For a random unit direction $u$ over the pooled rows $P$ (live rows plus the detached queue, as for the v2 pooled floor):

$$
r_u = \frac{\operatorname{std}(Pu)}{\sqrt{\operatorname{tr}\operatorname{Cov}(P)/D}}, \qquad
\text{band} = \operatorname{mean}_u\big[\operatorname{relu}(0.7 - r_u)^2 + \operatorname{relu}(r_u - 1.5)^2\big]
$$

- $r_u = 1$ means the direction carries exactly the average share of variance. Directions weaker than 0.7x or stronger than 1.5x the average are penalised.
- The term is scale-free: multiplying all features by a constant leaves it unchanged, so it cannot be satisfied by inflating the features.
- It is applied twice: to all 128 pooled channels, and separately (with its own random directions) to the slow block, so that the slow block holds several independent slow features rather than one.
- The v2 absolute floors are kept, so features still cannot shrink to zero. With both band weights set to 0 the loss is identical to v2.

### Full objective

$$
\mathcal{L} = 2\,\mathcal{L}_{\text{pred}} + 10\,R_{\text{tok}} + 10\,R_{\text{glob}} + 0.5\,R_{\text{slow}} + 5\,\text{band}_{128} + 5\,\text{band}_{\text{slow}}
$$

### Config changes (`train.pooled_slow_svreg`)
| Key | v2 | v3 |
|---|---|---|
| `num_slow` (slow block = last k pooled channels) | 16 | **32** |
| `lam_band_glob` (band on all 128 channels) | none | **5.0** |
| `lam_band_slow` (band on the slow block) | none | **5.0** |
| `band_low`, `band_high` | none | **0.7, 1.5** |
| `lam_tok`, `lam_glob`, `beta`, `gamma_tok`, `gamma_glob`, `num_dirs`, `queue_rows`, `min_glob_rows` | 10, 10, 0.5, 1.0, 0.5, 512, 512, 32 | unchanged |

The band weights and range were chosen from a CPU test on synthetic data (`v3_band/tests/collapse_test_2factor.py`), where weight 5.0 with the range 0.7 to 1.5 kept a weak second factor best among the settings tried.

### New logged metrics
| Metric | Meaning |
|---|---|
| `band_glob`, `band_slow` | The two band terms (unweighted) |
| `rankme_queue` | RankMe (effective rank) of the live + queued pooled rows in the step, at most 128 |
| `top_eig_share` | Share of that pooled variance in the top direction |

Code changes: `physics_jepa/pooled_slow_svreg.py` (band and the new metrics), `physics_jepa/train.py` (passes the four new keys), and the new config `configs/train_activematter_pooled_slow_svreg_v3.yaml`.

---

## 3. Run setup

| Setting | Value |
|---|---|
| Command | `python -m physics_jepa.train_jepa configs/train_activematter_pooled_slow_svreg_v3.yaml train.run_name=pooled-slow-svreg-v3` |
| Data | The Well `active_matter`, 11 channels, frames resized 256 to 224, 4-frame context, next 4 frames as target, Gaussian input noise std 1.0 in the train and val loaders; 12,950 train / 1,776 val / 1,924 test windows (175 / 24 / 26 trajectories) |
| Model | `ConvEncoder` [16, 32, 64, 128, 128], res blocks [3, 3, 3, 9, 3] (2.06M parameters, output 128 x 14 x 14) + 2D conv predictor; 2.86M total. Shared encoder for context and target, no EMA, no stop-gradient |
| Optimisation | 30 epochs, micro-batch 8, 32 accumulation steps (global 256), LR 1e-3 cosine to 1e-6, weight decay 0.05 |
| Hardware | 1x NVIDIA A100-SXM4-40GB, account `ds_ga_1008_002-2026fa` |

All of these match v2 and VICReg. The known LR-warmup (`warmup_steps 0`) and grad-accumulation issues of the team baseline are present in all three runs. The val loader is not shuffled, so each val micro-batch holds 8 consecutive windows of one trajectory.

### Preemption and resume
- Job 64877 trained epochs 0 to 8 and was stopped near the end of epoch 9. The last checkpoint (`last.pt`) was from the end of epoch 8.
- Job 69680 logged `resumed from .../last.pt, starting at epoch 9` and ran epochs 9 to 29 in one process. Model, optimizer, LR scheduler and the GPU-hour counter were restored from the checkpoint. Slurm reported `restart 35` for this launch, so the job was requeued many times before it started training again.
- For the analysis, the 16 train logs of the interrupted epoch 9 from the first job are dropped and the two W&B runs are joined (`scripts/train_analysis.py`), giving 17 train logs per epoch and 30 val points. All curves are continuous across the join (dotted line in Figure 1).

---

## 4. Compute

| Item | v3 | v2 | VICReg |
|---|---|---|---|
| GPU-hours (training, counted in the checkpoint) | 9.61 A100-hours | 9.45 | about 9.6 |
| Wall-clock incl. the interrupted epoch | 9 h 53 min (3 h 10 min + 6 h 44 min) | 9 h 27 min | 9 h 38 min |
| Time per epoch | 19.2 min | 18.9 min | 19.3 min |
| Minutes per 100 micro-batches | 1.122 | 1.105 | 1.128 |
| Peak memory (PyTorch allocator) | 13.36 GB | 13.35 GB | not logged |
| GPU memory (nvidia-smi level) | 15.13 GB of 40 GB | 15.08 GB | 14.95 GB |
| GPU utilisation | median 100% | median 100% | median 100% |
| Energy | 2.2 kWh | 2.0 kWh | 2.2 kWh |
| Host RAM (RSS) | 4.1 GB median, 4.2 GB peak | 3.9 / 4.1 GB | 4.1 / 4.2 GB |

- The band adds a few small matrix products per step and costs about 1.5% in speed and nothing in memory.
- About 0.28 GPU-hours spent on the interrupted epoch are not included in the GPU-hour count but are included in the energy figure.
- Evaluation (job 71969) took a few GPU-minutes: feature extraction for the 12,950 train windows took about 3 minutes with bf16 autocast.

---

## 5. Training dynamics

![Loss terms](pooled_slow_svreg_v3_results/figures/fig1_loss_terms.png)

*Figure 1. v3 train (blue, every 100 micro-batches) and val (orange, end of epoch), with v2 train in grey.*

### Start and end values
| Term | Train first log | Train last log | Val epoch 0 | Val epoch 29 | v2 train last / val epoch 29 |
|---|---|---|---|---|---|
| Total loss | 3.590 | 0.161 | 3.720 | 2.926 | 0.074 / 3.900 |
| Prediction (`repr_loss`) | 0.364 | 0.033 | 0.377 | 0.034 | 0.023 / 0.027 |
| Token floor (`svreg_tok`) | 0.231 | 0.0022 | 0.183 | 0.209 | 0.0022 / 0.326 |
| Pooled floor (`svreg_glob`) | 0 (queue empty) | 0.0001 | 0.026 | 0.0028 | 0.0004 / 0.0046 |
| Slowness ratio (`slow_loss`, 1 = no slowness) | 1.107 | 0.046 | 1.127 | 1.056 | 0.006 / 1.083 |
| `band_glob` | | 0.0058 | 0.033 | 0.021 | |
| `band_slow` | | 0.0041 | 0.029 | 0.022 | |
| `pooled_std` | 0.040 | 0.873 | 0.185 | 0.209 | 1.434 / 0.179 |
| `tok_between_std` | 0.520 | 1.382 | 0.680 | 0.548 | 1.791 / 0.454 |
| `rankme_queue` | | 10.1 | 9.2 | 8.4 | not logged |
| `top_eig_share` | | 0.26 | 0.55 | 0.51 | not logged |

The logged totals match the objective exactly (last train log: 2·0.0327 + 10·0.0022 + 10·0.0001 + 0.5·0.0464 + 5·0.0058 + 5·0.0041 = 0.1612; final val: 0.068 + 2.091 + 0.028 + 0.528 + 0.103 + 0.109 = 2.926).

### Epochs 0 to 4: floors switch on, the pooled scale is held back
- The token and pooled floors are met in the first one to two epochs, on the same curves as v2.
- The difference from v2 is the pooled scale. In v2, `pooled_std` passed 1.0 during epoch 0 and kept rising to 1.43. In v3 it rises more slowly to about 0.85 by epoch 3 and then stays between 0.84 and 0.88 for the rest of the run. The band makes growth along a single direction costly, so the large directions stop growing.
- `rankme_queue` starts at 88 (random initial features) and drops to about 6 by epoch 3 as the encoder organises its features.

### Epochs 4 to 15: the spectrum spreads out
- `band_slow` drops by a factor of 4 between epochs 4 and 6 (0.015 to 0.007): the 32-channel slow block spreads its variance over several directions early. `band_glob` falls more gradually, from 0.022 at epoch 4 to 0.007 at epoch 15.
- Over the same period `rankme_queue` rises from 5.9 to 9.2 and `top_eig_share` falls from 0.39 to 0.27. Both level off after epoch 15, at about 9.5 to 10.2 and 0.24 to 0.26. The per-step value matches the eval features closely (RankMe 11.2, top share 0.27; section 8).
- Neither band term goes to zero. Section 8 explains why it levels off where it does.

![Spectrum monitors](pooled_slow_svreg_v3_results/figures/fig2_spectrum_monitors.png)

*Figure 2. Effective rank and top-direction share of the pooled rows in each step. Train batches are shuffled; val batches are consecutive windows of a few trajectories, so val values are lower-rank by construction. Grey dashed lines: v2 eval features.*

### Epochs 15 to 29: prediction and slowness
- Train and val prediction loss stay on top of each other (0.032 / 0.034 at epoch 29), so the predictor does not overfit. Prediction loss is about 25% higher than v2 at every epoch after 10.
- The slowness ratio levels off at about 0.042, against 0.006 in v2. Within a shuffled batch, the distance between a clip's context and target slow features is now about 4% of the distance between two different clips, against 0.6% in v2. The slow block is twice as wide and the band forces its variance onto several directions, and not all of them become slow.

### Per-epoch values (train = mean of 17 logs; val = end of epoch)
| Ep | train loss | train repr | train slow | train band_glob | train band_slow | train pooled_std | train rankme_q | train top_share | val loss | val repr | val tok | val slow | val pooled_std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2.715 | 0.574 | 0.329 | 0.0243 | 0.0217 | 0.285 | 20.5* | 0.450 | 3.720 | 0.377 | 0.183 | 1.127 | 0.185 |
| 2 | 0.921 | 0.213 | 0.129 | 0.0239 | 0.0205 | 0.743 | 5.9 | 0.407 | 3.255 | 0.186 | 0.188 | 1.101 | 0.232 |
| 4 | 0.621 | 0.134 | 0.103 | 0.0223 | 0.0146 | 0.855 | 5.9 | 0.391 | 3.207 | 0.126 | 0.202 | 1.112 | 0.235 |
| 6 | 0.462 | 0.106 | 0.083 | 0.0191 | 0.0068 | 0.872 | 6.8 | 0.382 | 3.207 | 0.101 | 0.210 | 1.094 | 0.220 |
| 8 | 0.368 | 0.087 | 0.065 | 0.0137 | 0.0063 | 0.842 | 7.8 | 0.340 | 3.075 | 0.076 | 0.207 | 1.078 | 0.213 |
| 10 | 0.294 | 0.070 | 0.059 | 0.0101 | 0.0050 | 0.855 | 8.5 | 0.307 | 3.186 | 0.061 | 0.223 | 1.073 | 0.202 |
| 14 | 0.225 | 0.054 | 0.050 | 0.0071 | 0.0045 | 0.845 | 9.1 | 0.266 | 3.113 | 0.050 | 0.221 | 1.060 | 0.200 |
| 18 | 0.190 | 0.042 | 0.044 | 0.0060 | 0.0042 | 0.830 | 9.4 | 0.250 | 2.948 | 0.042 | 0.209 | 1.061 | 0.206 |
| 22 | 0.169 | 0.036 | 0.044 | 0.0057 | 0.0041 | 0.873 | 9.5 | 0.246 | 2.913 | 0.038 | 0.206 | 1.060 | 0.210 |
| 26 | 0.158 | 0.033 | 0.043 | 0.0055 | 0.0040 | 0.875 | 9.6 | 0.240 | 2.951 | 0.034 | 0.211 | 1.054 | 0.208 |
| 29 | 0.155 | 0.032 | 0.042 | 0.0054 | 0.0041 | 0.879 | 9.6 | 0.241 | 2.926 | 0.034 | 0.209 | 1.056 | 0.209 |

\*Includes the random-initialisation value of 88 at the first step. Every epoch is listed in `pooled_slow_svreg_v3_results/data/train_analysis.txt`.

---

## 6. Val loss compared with v2

![Val loss by term](pooled_slow_svreg_v3_results/figures/fig3_val_loss_by_term.png)

*Figure 3. Weighted val loss terms, v2 (left) and v3 (right).*

| Weighted val term, epoch 29 | v2 | v3 | Change |
|---|---|---|---|
| 10 · svreg_tok | 3.258 | 2.091 | -1.167 |
| 0.5 · slow_loss | 0.542 | 0.528 | -0.014 |
| 2 · repr_loss | 0.054 | 0.068 | +0.014 |
| 10 · svreg_glob | 0.046 | 0.028 | -0.018 |
| 5 · band_glob + 5 · band_slow | | 0.212 | +0.212 |
| **Total** | **3.900** | **2.926** | **-0.974** |

- In v2 the val loss reached its minimum at epoch 10 and then rose to 3.90. The rise came entirely from the token floor, measured on val batches that hold 8 consecutive windows of a single trajectory. As v2 became more constant along each trajectory, the spread inside those batches shrank and the floor penalty grew.
- In v3 the token-floor term stays flat at about 0.21, and the val loss falls to 2.90 to 2.95 from epoch 15 onward.
- Figure 4 shows why. v3 keeps more spread between consecutive windows of one trajectory: val `tok_between_std` is 0.55 at epoch 29 against 0.45 for v2, and val `pooled_std` is 0.21 against 0.18. The eval features confirm this (section 8): 58% of v3's pooled variance is between trajectories, against 89% for v2.
- Both val curves are measured on unshuffled, noisy single-trajectory batches. The lower v3 val loss reflects the difference in within-trajectory variation and is not a direct measure of feature quality; the probes in section 7 are.

![Spread, v2 vs v3](pooled_slow_svreg_v3_results/figures/fig4_spread_v2_vs_v3.png)

*Figure 4. Spread between the clips of a micro-batch, v2 (grey) and v3 (blue/orange).*

---

## 7. Evaluation

### Protocol
- Frozen encoder from the final checkpoint `ConvEncoder_29.pth` (no val-based checkpoint selection, same rule as v2 and VICReg). Features: (128, 14, 14) mean-pooled to 128-d, no input noise, all windows at stride 1. Extracted with bf16 autocast (`amp: true` in `meta.json`); v2 and VICReg were extracted in fp32.
- **Official (score.py protocol):** StandardScaler on features and labels; Ridge with λ ∈ {1e-3, 1e-2, 0.1, 1, 10, 100} and kNN (Euclidean, uniform) with k ∈ {5, 10, 20, 50}, each selected on val; test evaluated once.
- **eval_probe.py (secondary):** SGD linear head (lr {1e-3, 1e-2} x wd {0, 1e-4, 1e-3, 1e-2, 0.1}) and a 56-setting kNN grid; also reports per-trajectory averaged predictions.

### Results, score.py protocol
| Probe | Split | α | ζ | Mean | Selected | v2 mean | VICReg mean |
|---|---|---|---|---|---|---|---|
| Ridge | val | 0.013 | 0.283 | **0.148** | λ = 0.001 | 0.202 | 0.259 |
| Ridge | **test** | **0.034** | **0.271** | **0.153** | | 0.203 | 0.271 |
| kNN | val | 0.018 | 0.379 | **0.199** | k = 10 | 0.251 | 0.241 |
| kNN | **test** | **0.026** | **0.443** | **0.235** | | 0.297 | 0.307 |
| Train mean | val / test | | | 0.815 / 0.861 | | | |

Val and test agree for the linear probe (0.148 / 0.153). kNN loses 0.036 from val to test, a smaller gap than v2 (0.251 to 0.297, 0.046) and VICReg (0.241 to 0.307, 0.066).

Val grids (mean MSE):

| λ | 0.001 | 0.01 | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|---|---|
| **v3** | **0.148** | 0.148 | 0.153 | 0.177 | 0.211 | 0.243 |
| v2 | **0.202** | 0.205 | 0.217 | 0.230 | 0.247 | 0.269 |
| VICReg | 0.259 | 0.259 | 0.259 | **0.259** | 0.259 | 0.270 |

| k | 5 | 10 | 20 | 50 |
|---|---|---|---|---|
| **v3** | 0.200 | **0.199** | 0.208 | 0.230 |
| v2 | 0.262 | **0.251** | 0.258 | 0.277 |
| VICReg | 0.250 | **0.241** | 0.251 | 0.273 |

- The selected λ is still at the edge of the grid (0.001), but the curve is now flat between 0.001 and 0.1 (0.148 to 0.153), where v2's rose from 0.202 to 0.217. The v3 linear fit no longer depends on the very smallest directions, so it is more robust to regularisation. v3 is better than v2 and VICReg at every λ and every k in the grids.

### Results, eval_probe.py (secondary, not official)
| Probe | v3 val / test | v2 val / test | VICReg val / test |
|---|---|---|---|
| SGD linear (lr 1e-2, wd 0) | 0.225 / **0.194** | 0.259 / 0.284 | 0.262 / 0.270 |
| kNN (k 10, cosine, distance-weighted) | 0.190 / **0.208** | 0.242 / 0.276 | 0.227 / 0.338 |
| SGD linear, averaged per trajectory | 0.145 / **0.108** | 0.179 / 0.194 | / 0.168 |
| kNN, averaged per trajectory | 0.091 / **0.101** | 0.143 / 0.162 | / 0.147 |

- v3 also leads on every secondary number. The gap between the SGD head and closed-form ridge (test 0.194 against 0.153) is much smaller than for v2 (0.284 against 0.203), because the standardised features are better conditioned (condition number 2.4e7 against 9e8), so 100 epochs of SGD get closer to the least-squares solution. The score.py number remains the one to report.
- Averaging predictions over each trajectory (α and ζ are constant per trajectory) halves the error, to about 0.10 test for both probes.

---

## 8. Feature diagnostics

Computed on the saved eval features with `scripts/eval_analysis.py` and `v3_band/scripts/analysis/check_v2_features.py --num_slow 32` (val only for the R² and ridge checks; outputs in `pooled_slow_svreg_v3_results/data/`).

| Diagnostic (pooled eval features) | v3 | v2 | VICReg |
|---|---|---|---|
| RankMe, train / val / test | **11.2 / 11.0 / 11.2** | 4.8 / 4.7 / 5.0 | 31.7 / 34.3 / 30.7 |
| Variance in top 1 / top 2 PCs (train) | **27% / 46%** | 77% / 94% | 82% / 91% |
| PCs for 90% / 99% of variance (train) | **6 / 9** | 2 / 4 | 2 / 19 |
| Dead dimensions (std < 1e-3) | 0 / 128 | 0 / 128 | 0 / 128 |
| Per-channel std, min / median / max | 0.13 / 0.74 / 3.36 | 0.11 / 1.00 / 10.5 | 0.017 / 0.053 / 0.167 |
| Condition number, standardised features | 2.4e7 | 9e8 | 1.2e5 |
| Between-trajectory share of variance, train / val / test | 58% / 60% / 58% | 89% / 90% / 87% | 59% / 49% / 62% |
| Between-trajectory share, slow block / rest (train) | 69% / 53% (32 ch) | 96% / 87% (16 ch) | 59% / 59% |
| Slow block RankMe / top-direction share | **9.1 / 30%** | 2.3 / 95% | 7.4 / 83% |
| Pooled std over 8 random / 8 consecutive val windows | 0.87 / 0.16 | 1.36 / 0.13 | 0.045 / 0.012 |

![Feature spectrum](pooled_slow_svreg_v3_results/figures/fig6_feature_spectrum.png)

*Figure 6. Eigenvalue spectrum of the pooled train features. v3 (blue) has a flat top of about 6 to 8 directions and then a fast decay; v2 (grey) has 2 to 4 dominant directions.*

### The spectrum: wider at the top, still steep in the tail
- The top of the spectrum is much flatter than in v2: the first 6 directions hold 27%, 20%, 19%, 15%, 8% and 7% of the raw variance (v2: 77%, 17%, 4%, 1%, 0.2%, 0.1%). This is exactly what the band asks for.
- Beyond about 9 directions the variance still falls steeply (1e-4 by PC 16, 1e-8 by PC 128). The tail sits about 10x above v2's but far below VICReg's, so RankMe stops at 11 rather than reaching the STEPS.md target of 15.
- **Why the band stops at about 10 directions.** The band is measured on random directions. If the variance is spread equally over $k$ directions, a random direction sees $r_u^2 \approx \chi^2_k / k$. A simulation of that distribution (seed 42) gives the following band penalty:

| Equal directions k | 4 | 6 | 8 | 11 | 16 | 32 |
|---|---|---|---|---|---|---|
| Share of random directions inside [0.7, 1.5] | 68% | 78% | 84% | 90% | 95% | 99% |
| Band penalty | 0.015 | 0.006 | 0.003 | 0.001 | 0.0003 | 0.0000 |

  The final train `band_glob` of 0.0054 matches about 6 to 7 equal directions, and the penalty, and with it the gradient, vanishes by about 16 directions. A random-direction band with this range cannot see the difference between 16 and 128 directions, so it cannot push RankMe much past the low teens. Raising `lam_band_glob` alone would mostly sharpen the top 6 to 10 directions; a tighter range (for example 0.85 to 1.2) or a penalty on the smallest eigenvalues would be needed to go further.

### Where ζ lives now
| Ridge on (standardised PCs), val | v3 α | v3 ζ | v2 α | v2 ζ |
|---|---|---|---|---|
| All 128 dims | 0.013 | **0.283** | 0.011 | 0.393 |
| Top 4 PCs only | 0.053 | 0.801 | 0.064 | 0.748 |
| Top 8 PCs only | 0.045 | 0.570 | 0.043 | 0.671 |
| Top 16 PCs only | 0.031 | 0.501 | 0.020 | 0.518 |
| Top 32 PCs only | 0.023 | 0.410 | 0.015 | 0.461 |
| PCs 2..128 only (top PC removed) | 0.877 | 0.296 | 0.802 | 0.372 |

- PC 1 (34% of the standardised variance) is α (single-direction R² 0.86) and is almost entirely between-trajectory (95%). Removing it leaves ζ nearly as good as before, as in v2.
- ζ now sits in larger directions. In the raw features, PC 5 (8.5% of the variance) has single-direction ζ R² 0.18 and PC 6 (7.1%) has 0.10. In v2 the best ζ direction (PC 4, R² 0.15) held 1.4% of the variance, and the rest of ζ was spread over directions below 0.1%. ζ still benefits from the whole space (0.41 with 32 PCs, 0.28 with all 128), which is why λ = 0.001 is still selected, but the dependence is weaker.

### The slow block now holds ζ
| Slow block | v3 (last 32 channels) | v2 (last 16 channels) |
|---|---|---|
| RankMe / top-direction share | **9.1 / 30%** | 2.3 / 95% |
| Top direction: R² α / R² ζ | 0.48 / 0.01 | 0.90 / -0.03 |
| Best ζ direction (share of block variance, R² ζ) | **direction 4 (13%), 0.17**; direction 3 (15%), 0.13 | direction 4 (0.1%), 0.12 |
| Ridge on the slow block only: α / ζ / mean | 0.026 / **0.378** / 0.202 | 0.024 / 0.494 / 0.259 |

The slow-block band did what it was designed for: the block now has several directions of similar size, and two of them, with 13% and 15% of the block's variance, carry ζ. The slow block alone now predicts as well as all 128 v2 channels did (val mean 0.202 against v2's full-feature 0.202).

### kNN and whitening
| kNN, val | v3 α | v3 ζ | v3 mean | v2 mean |
|---|---|---|---|---|
| score.py style (standardised features) | 0.018 | 0.379 | **0.199** | 0.251 |
| PCA-whitened top 8 PCs | 0.019 | 0.389 | 0.204 | |
| PCA-whitened top 16 PCs | 0.021 | 0.401 | 0.211 | 0.234 |
| PCA-whitened top 32 PCs | 0.017 | 0.355 | 0.186 | 0.223 |

In v2, whitening the top 32 directions improved kNN from 0.251 to 0.223. In v3 the plain score.py kNN (0.199) already beats that whitened v2 number, and whitening adds only 0.013. The encoder now produces most of the spread that kNN needs.

### What this means for the v2 explanation
The v2 report attributed v2's linear gain mainly to trajectory-level features (89% of the variance between trajectories). v3 is back to VICReg's level (58% against 59%), yet its linear probe is 25% better than v2 and 44% better than VICReg. The share of between-trajectory variance is therefore not what drives the probe. What matters is that the directions that carry α and ζ are each large enough and spread out enough for both probes to use. α sits in one strongly between-trajectory direction in all three runs; ζ needed the spectrum to open up.

---

## 9. Side-by-side

| | VICReg | v2 | v3 |
|---|---|---|---|
| Anti-collapse term | 40·std + 2·cov on tokens | 10·tok floor + 10·pooled floor + 0.5·slowness (16 ch) | v2 + 5·band(128) + 5·band(slow, 32 ch) |
| Commit | `832af2d` | `830c1bb` | `bd4ca0d` |
| score.py receipt | `file 118ebfd61b11` | `file fc5aa59ee40f` | `file 4df99cee9399` |
| **score.py linear, val / test** | 0.259 / 0.2708 | 0.202 / 0.2027 | **0.148 / 0.1528** |
| Linear test α / ζ | 0.098 / 0.444 | **0.028** / 0.378 | 0.034 / **0.271** |
| **score.py kNN, val / test** | 0.241 / 0.3073 | 0.251 / 0.2973 | **0.199 / 0.2347** |
| kNN test α / ζ | 0.124 / 0.491 | **0.009** / 0.586 | 0.026 / **0.443** |
| eval_probe linear / kNN test | 0.270 / 0.338 | 0.284 / 0.276 | **0.194 / 0.208** |
| RankMe (train features) | **31.7** | 4.8 | 11.2 |
| PCs for 90% / 99% variance | 2 / 19 | 2 / 4 | **6** / 9 |
| Top-direction share | 82% | 77% | **27%** |
| Between-trajectory variance share | 59% | 89% | 58% |
| Final prediction loss, val | | **0.027** | 0.034 |
| Final val loss | 3.35 | 3.90 (min 3.41 at epoch 10) | 2.93 |
| GPU-hours / peak memory | about 9.6 / 14.95 GB (nvidia-smi) | **9.45** / 13.35 GB | 9.61 / 13.36 GB |
| Energy | 2.2 kWh | **2.0 kWh** | 2.2 kWh |

All three runs used the same data, model, optimiser, schedule, seed and evaluation protocol, so the differences in probe results are attributable to the anti-collapse term.

---

## 10. Which v3 changes helped or hurt

### Against the targets set before training (STEPS.md)
| Target | Result | Met |
|---|---|---|
| Linear mean below 0.2027 (v2 receipt) | 0.1528 | **Yes**, by 25% |
| kNN ζ below 0.49 | 0.443 test (0.379 val) | **Yes** |
| Ridge λ no longer 0.001 | Still 0.001, but the curve is flat up to 0.1 | Partly |
| Eval RankMe above 15 | 11.2 | No |
| Slow block top-direction share well below 95%, some slow direction with clear ζ R² | 30%; two directions with ζ R² 0.13 and 0.17 | **Yes** |
| `top_eig_share` below 0.5 during training | 0.24 | **Yes** |

### Per change
All three changes were made in one run, so their effects cannot be separated exactly. The evidence for each:

| Change | Evidence | Verdict |
|---|---|---|
| **Band on all 128 pooled channels** | Top-direction share 77% to 27%, RankMe 4.8 to 11.2, flat top of about 6 directions; ζ now visible in directions with several % of the variance; kNN improves without whitening. | **Helped.** The main source of the kNN gain and of the more robust linear fit. Limited by its random-direction design to roughly 10 to 16 directions (section 8). |
| **Band on the slow block** | Slow-block RankMe 2.3 to 9.1, top share 95% to 30%; two slow directions carry ζ; the slow block alone matches all of v2 (val 0.202). | **Helped.** Most likely the main source of the ζ gain in the linear probe, as the CPU two-factor test predicted. |
| **Slow block widened from 16 to 32 channels** | Gives the slow band more room; together with the slow band, the likely cause of the weaker slowness (ratio 0.042 against 0.006). | **Neutral to helpful** for the probes; cannot be separated from the slow band without an ablation. |
| **Side effects of the three together** | Prediction loss about 25% higher; slowness 7x weaker; between-trajectory share 89% to 58%; α slightly worse (linear 0.028 to 0.034, kNN 0.009 to 0.026). | **Small cost in α**, far outweighed by the ζ gain (linear ζ 0.378 to 0.271). No cost in compute. |

### Next steps
1. **Adopt v3 as the base configuration**, since it is the best run on both official probes.
2. **Ablations to separate the changes**, one at a time under new run names (STEPS.md section 5): `pooled-slow-svreg-v3-globonly` (`lam_band_slow=0`) to measure the slow-block band, and a run with `num_slow=16` and both bands to measure the widening. Based on this analysis, the slow-block band is expected to matter most for linear ζ.
3. **Push the spectrum further** if more rank is wanted: a tighter band range (for example `band_low` 0.85, `band_high` 1.2) is the most direct change, since the current range stops giving gradient at about 16 directions. Watch α: the α cost may grow as variance is spread further.
4. **Recover α** if needed: `beta` 1.0 to strengthen slowness, checking that ζ holds.
5. Probe an earlier checkpoint on val only, and run additional seeds once a configuration is chosen. All comparisons here are single-seed.

---

## 11. Caveats

- Single seed (42), single run, final-epoch checkpoint.
- The resume restored model, optimizer and scheduler but not the random-number state, so the data order and random directions after epoch 9 differ from an uninterrupted run. cuDNN is also not deterministic.
- v3 features were extracted with bf16 autocast; v2 and VICReg features in fp32. The effect on a 128-d mean-pooled feature is expected to be far smaller than the differences reported here, but it has not been measured.
- `rankme_queue` and `top_eig_share` during training are computed on the roughly 270 (train) or 490 (val) pooled rows available in each step. Val training metrics come from unshuffled batches and are not comparable to train values.
- The band analysis in section 8 assumes equal-sized directions and ignores the finite number of rows; it explains the order of magnitude, not exact values.
- The LR-warmup and grad-accumulation issues of the team baseline are present, as in v2 and VICReg.

---

## Files

| Path | Contents |
|---|---|
| `pooled_slow_svreg_v3_results/figures/` | Figures 1 to 6 (`fig2_spectrum_monitors_training_only.png` is Figure 2 without the eval reference lines) |
| `pooled_slow_svreg_v3_results/scripts/parse_wandb.py` | Reads the W&B offline `.wandb` files into JSON |
| `pooled_slow_svreg_v3_results/scripts/train_analysis.py` | Joins the two training segments and prints the training tables |
| `pooled_slow_svreg_v3_results/scripts/plots_train.py` | Figures 1 to 4 |
| `pooled_slow_svreg_v3_results/scripts/eval_analysis.py` | Re-runs the score.py probes, computes the section 8 diagnostics for v3, v2 and VICReg, figures 5 and 6 |
| `pooled_slow_svreg_v3_results/data/train_analysis.txt` | Full per-epoch training output |
| `pooled_slow_svreg_v3_results/data/eval_analysis.json`, `eval_analysis.txt` | Probe and diagnostic results for the three runs |
| `pooled_slow_svreg_v3_results/data/pssv3_checks.txt`, `.json` | Output of `check_v2_features.py --num_slow 32` on the v3 features |
