# Pooled Slow SVReg v4 ("tight band"): changes from v3, training and evaluation results

**Run:** `active_matter-4frames-cnn-jepa-pooled-slow-svreg-v4` · Slurm job 72884 for training, job 74154 for evaluation · W&B offline run `20261211_072757`
**Code:** same as v3 (branch `checkpoint-resume`, commit `bd4ca0d` or later); v4 is a config-only override · **Trained:** 2026-12-11 · **Seed:** 42

---

## 1. Headline

Official protocol: `score.py --test` (z-scored features and labels, Ridge with λ selected on val, kNN with k selected on val, all stride-1 windows). Lower is better.

| Test MSE (z-scored labels) | α (alpha) | ζ (zeta) | **Mean** | v3 mean | v2 mean | VICReg mean | Change vs v3 | Change vs VICReg |
|---|---|---|---|---|---|---|---|---|
| Predict train mean (no model) | 0.747 | 0.975 | 0.861 | 0.861 | 0.861 | 0.861 | | |
| **Linear (ridge, λ = 0.001)** | 0.0320 | 0.2809 | **0.1564** | **0.1528** | 0.2027 | 0.2708 | +2.4% | **-42%** |
| **kNN (k = 5)** | 0.0316 | **0.4048** | **0.2182** | 0.2347 | 0.2973 | 0.3073 | **-7.0%** | **-29%** |

| Val MSE (score.py protocol) | Linear | kNN |
|---|---|---|
| **Pooled Slow SVReg v4** | **0.136** | **0.173** |
| Pooled Slow SVReg v3 | 0.148 | 0.199 |
| Pooled Slow SVReg v2 | 0.202 | 0.251 |
| VICReg | 0.259 | 0.241 |

- **On val, v4 is the best run on both probes.** Linear improves from 0.148 to 0.136 (-8%) and kNN from 0.199 to 0.173 (-13%), both through ζ (linear val ζ 0.283 to 0.255, kNN val ζ 0.379 to 0.317).
- **On test the picture is split.** kNN improves by 7% (0.2347 to 0.2182, ζ 0.443 to 0.405), the best kNN number so far. The linear probe is 0.004 worse than v3 (0.1564 against 0.1528): α improves slightly (0.034 to 0.032) and ζ gets slightly worse (0.271 to 0.281).
- **The v3-to-v4 differences are about the size of the sampling noise of 24 val / 26 test trajectories** (section 7, trajectory bootstrap). Only the val kNN gain is clearly outside the noise. Both v3 and v4 remain far ahead of v2 and VICReg on every probe and split.
- **The tighter band did what it was designed to do, but less strongly than expected.** RankMe of the eval features rises from 11.2 to 14.0 (target was roughly 2x), the top direction now holds less of the variance during training (0.19 against 0.24), and PCs 7 to 10 carry 14% of the variance instead of 4%. The band stays active through the whole run instead of fading out as it did in v3.
- **Cost:** prediction loss about 19% higher than v3 at the end, slowness about 20% weaker, α slightly worse on val. Compute is unchanged (9.60 A100-hours, 13.35 GB peak memory).
- **Recommendation for the leaderboard: submit v4** (section 11). It wins on val on both probes, which is the pre-registered decision rule; the linear test difference against v3 is within noise.

**Official receipt** (`pooled-slow-svreg-v4.txt`, same score.py hash `da90da7af110` as all earlier receipts, so all four runs are directly comparable):

```text
MSE on test
file                      F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
pooled-slow-svreg-v4.npz  4    0.0320    0.2809  0.1564  0.001  0.0316  0.4048  0.2182   5

receipt pooled-slow-svreg-v4.npz  file 1ea37f2079cb  score.py da90da7af110  F 4  d 128  linear 0.1564  kNN 0.2182
```

For reference, the earlier receipts:

```text
receipt pooled-slow-svreg-v3.npz  file 4df99cee9399  score.py da90da7af110  F 4  d 128  linear 0.1528  kNN 0.2347
receipt pooled-slow-svreg-v2.npz  file fc5aa59ee40f  score.py da90da7af110  F 4  d 128  linear 0.2027  kNN 0.2973
receipt vicreg.npz                file 118ebfd61b11  score.py da90da7af110  F 4  d 128  linear 0.2708  kNN 0.3073
```

The receipt was cross-checked three ways: the `score_protocol` block written by `eval_probe.py` in job 74154, the val and test tables printed by score.py in the same job, and a local re-run of the unmodified score.py probe functions on the same `.npz` (`scripts/eval_analysis.py` from the v3 report). All three agree to the fourth decimal, and the same local re-run reproduces the v3 receipt exactly.

![Val and test MSE, all four runs](pooled_slow_svreg_v4_results/figures/fig1_val_test_mse.png)

*Figure 1. score.py val (top) and test (bottom) MSE per target, linear (left) and kNN (right).*

---

## 2. Changes from v3

v4 is v3 with one change: the relative band range is tightened from **[0.7, 1.5] to [0.8, 1.3]**. Code, data, model, optimiser, schedule, seed, loss weights, slow-block width and all other loss settings are identical. No code was changed, so the run carries no new implementation risk.

### Why
The v3 analysis left three observations:

1. **Almost all remaining error is in ζ.** v3 test linear was α 0.034, ζ 0.271. α contributes about 0.017 to the mean and ζ about 0.135, so any meaningful gain had to come from ζ.
2. **ζ information sits in the smaller principal components, and the band was the only lever that moved ζ.** From v2 to v3 the band took the spectrum from 2 to 4 directions to about 6 to 9 (RankMe 4.8 to 11.2) and linear ζ from 0.378 to 0.271. Directions beyond about the 9th still held very little variance (PC 10 0.3%, PC 16 below 0.01%).
3. **By the end of v3 the band had gone quiet.** The band is measured on random directions. If variance is spread equally over k directions, a random direction sees $r_u^2 \approx \chi^2_k / k$, and at [0.7, 1.5] the penalty is essentially zero once k reaches about 12 to 16. The penalty measured on the v3 eval features was 0.005 (logged final `train/band_glob` 0.0054), with 78% of random directions already inside the band. `rankme_queue` levelled off at about 9.5 from epoch 15 onward.

A tighter range changes which spectra count as satisfied, so the band keeps pushing variance into more directions. On the v3 features, [0.8, 1.3] gives a penalty about 3x larger (0.017 against 0.005), and its penalty only vanishes at about 24 to 32 equal directions instead of about 12 to 16, roughly twice as many.

### Why [0.8, 1.3] and not tighter, and not a larger weight
- v3 had already paid a small α cost for spreading variance (linear α 0.028 to 0.034). [0.8, 1.3] roughly doubles the number of directions the band asks for; [0.85, 1.2] or [0.9, 1.1] ask for 30 to 60 or more, a larger step with more risk to α in a single run before the deadline.
- Raising `lam_band_glob` or `lam_band_slow` at [0.7, 1.5] would scale a gradient that was already near zero on the v3 features; it would sharpen the top 6 to 10 directions but not open up more.
- The same range applies to the slow-block band (both bands share `band_low` and `band_high`), which is where the ζ directions appeared in v3.

### The band (unchanged formula, new range)
For a random unit direction $u$ over the pooled rows $P$ (live rows plus the detached queue):

$$
r_u = \frac{\operatorname{std}(Pu)}{\sqrt{\operatorname{tr}\operatorname{Cov}(P)/D}}, \qquad
\text{band} = \operatorname{mean}_u\big[\operatorname{relu}(0.8 - r_u)^2 + \operatorname{relu}(r_u - 1.3)^2\big]
$$

### Full objective (unchanged weights)

$$
\mathcal{L} = 2\,\mathcal{L}_{\text{pred}} + 10\,R_{\text{tok}} + 10\,R_{\text{glob}} + 0.5\,R_{\text{slow}} + 5\,\text{band}_{128} + 5\,\text{band}_{\text{slow}}
$$

### Config changes (`train.pooled_slow_svreg`)
| Key | v2 | v3 | v4 |
|---|---|---|---|
| `band_low` | none | 0.7 | **0.8** |
| `band_high` | none | 1.5 | **1.3** |
| `lam_band_glob`, `lam_band_slow` | none | 5.0, 5.0 | unchanged |
| `num_slow` | 16 | 32 | unchanged |
| `lam_tok`, `lam_glob`, `beta`, `gamma_tok`, `gamma_glob`, `num_dirs`, `queue_rows`, `min_glob_rows` | 10, 10, 0.5, 1.0, 0.5, 512, 512, 32 | unchanged | unchanged |

The training log of job 72884 confirms the loss was built with `band_low 0.8`, `band_high 1.3` and all other values as above. The same settings are written out as a standalone config in `v4_band_tight/configs/train_activematter_pooled_slow_svreg_v4.yaml` (diff against v3: `v4_band_tight/v4_vs_v3_config.diff`).

---

## 3. Run setup

| Setting | Value |
|---|---|
| Command | `sbatch --account=ds_ga_1008_002-2026fa --partition=c12m85-a100-1 scripts/slurm/train_1gpu.sbatch configs/train_activematter_pooled_slow_svreg_v3.yaml train.run_name=pooled-slow-svreg-v4 train.pooled_slow_svreg.band_low=0.8 train.pooled_slow_svreg.band_high=1.3` |
| Data | The Well `active_matter`, 11 channels, frames resized 256 to 224, 4-frame context, next 4 frames as target, Gaussian input noise std 1.0 in the train and val loaders; 12,950 train / 1,776 val / 1,924 test windows (175 / 24 / 26 trajectories) |
| Model | `ConvEncoder` [16, 32, 64, 128, 128], res blocks [3, 3, 3, 9, 3] (2.06M parameters, output 128 x 14 x 14) + 2D conv predictor; shared encoder for context and target, no EMA, no stop-gradient |
| Optimisation | 30 epochs, micro-batch 8, 32 accumulation steps (global 256), LR 1e-3 cosine to 1e-6, weight decay 0.05 |
| Hardware | 1x NVIDIA A100-SXM4-40GB, account `ds_ga_1008_002-2026fa` |

All of these match v3, v2 and VICReg. The known LR-warmup (`warmup_steps 0`) and grad-accumulation issues of the team baseline are present in all four runs. The val loader is not shuffled, so each val micro-batch holds 8 consecutive windows of one trajectory.

Unlike v3, v4 trained all 30 epochs in one process with no preemption or resume. Slurm reported `restart 98` for the launch, so the job was requeued many times before training started, but once it started it ran to completion. All 30 val points and 510 train logs (17 per epoch) are present.

---

## 4. Compute

| Item | v4 | v3 | v2 | VICReg |
|---|---|---|---|---|
| GPU-hours (training, counted in the checkpoint) | 9.60 A100-hours | 9.61 | 9.45 | about 9.6 |
| Wall-clock (training process) | 9 h 36 min | 9 h 53 min incl. interrupted epoch | 9 h 27 min | 9 h 38 min |
| Minutes per 100 micro-batches (median) | 1.124 | 1.122 | 1.105 | 1.128 |
| Peak memory (PyTorch allocator) | 13.35 GB | 13.36 GB | 13.35 GB | not logged |
| GPU memory (nvidia-smi level) | 15.12 GB of 40 GB | 15.13 GB | 15.08 GB | 14.95 GB |
| GPU utilisation | median 100% | median 100% | median 100% | median 100% |
| Energy (W&B GPU energy counter) | 2.6 kWh | 2.2 kWh | 2.0 kWh | 2.2 kWh |
| Host RAM (RSS), median / peak | 4.1 / 4.2 GB | 4.1 / 4.2 GB | 3.9 / 4.1 GB | 4.1 / 4.2 GB |

Changing the band range has no effect on cost. The energy figure is read from the cumulative counter in a single W&B run for v4; for v3 it was summed over two resumed segments, so the 0.4 kWh difference is more likely a measurement difference than a real one.

---

## 5. Training dynamics

![Training monitors](pooled_slow_svreg_v4_results/figures/fig2_training_monitors.png)

*Figure 2. Per-epoch means of the training monitors, v3 (blue) and v4 (green). Band, prediction and slowness panels are on a log scale.*

### Start and end values
| Term | v4 train first log | v4 train last log | v4 val epoch 0 | v4 val epoch 29 | v3 train last / val epoch 29 |
|---|---|---|---|---|---|
| Total loss | 3.590 | 0.211 | 3.919 | 2.968 | 0.161 / 2.926 |
| Prediction (`repr_loss`) | 0.364 | 0.037 | 0.419 | 0.039 | 0.033 / 0.034 |
| Token floor (`svreg_tok`) | 0.231 | 0.0027 | 0.162 | 0.196 | 0.0022 / 0.209 |
| Pooled floor (`svreg_glob`) | 0 (queue empty) | 0.0002 | 0.033 | 0.0036 | 0.0001 / 0.0028 |
| Slowness ratio (`slow_loss`, 1 = no slowness) | 1.106 | 0.049 | 1.144 | 1.045 | 0.046 / 1.056 |
| `band_glob` | | 0.0101 | 0.064 | 0.038 | 0.0058 / 0.021 |
| `band_slow` | | 0.0068 | 0.048 | 0.036 | 0.0041 / 0.022 |
| `pooled_std` | 0.040 | 0.763 | 0.169 | 0.192 | 0.872 / 0.209 |
| `tok_between_std` | 0.520 | 1.347 | 0.695 | 0.577 | 1.382 / 0.548 |
| `rankme_queue` | | 12.5 | 10.9 | 9.7 | 10.1 / 8.4 |
| `top_eig_share` | | 0.21 | 0.56 | 0.47 | 0.26 / 0.51 |

The logged total matches the objective (last train log: 2·0.0369 + 10·0.0027 + 10·0.0002 + 0.5·0.0485 + 5·0.0101 + 5·0.0068 = 0.211).

### Epochs 0 to 5: a stronger band from the start
- The token and pooled floors are met in the first one to two epochs, on the same curves as v2 and v3.
- `band_glob` starts about twice as high as in v3 (epoch mean 0.042 to 0.049 over epochs 0 to 5, against 0.021 to 0.024), as expected from the tighter target. `band_slow` falls quickly in both runs, faster in v4 (0.037 to 0.009 by epoch 4).
- `pooled_std` grows to about 0.85 by epoch 4, as in v3, then drifts down to about 0.75 and stays there. The tighter band limits growth along the largest directions a little more.

### Epochs 5 to 20: the spectrum spreads further
- `rankme_queue` rises faster and further than in v3: 9.7 at epoch 10 (v3 8.5), 11.3 at epoch 15 (v3 9.2), and levels off at about 11.9 from epoch 22 (v3 9.6). `top_eig_share` falls to 0.19 (v3 0.24).
- `band_glob` falls from 0.045 to 0.010 over the same period and then levels off at about 0.009, about 1.7x the v3 plateau. In v3 the plateau corresponded to a band that was almost satisfied; in v4 it corresponds to about 8 equal directions under the new range (section 8), so the band keeps pushing for the whole run. It is held in balance by the prediction and slowness terms rather than switching off.

### Epochs 20 to 29: prediction and slowness
- Train and val prediction loss stay together (0.038 / 0.039 at epoch 29), so the predictor does not overfit. Prediction loss is about 19% higher than v3 at the end (0.038 against 0.032), within the 20% that the v4 plan set as healthy.
- The slowness ratio levels off at about 0.050 (v3 0.042). Slowness is about 20% weaker, again a small cost.

### Against the W&B watch list set before the run (`v4_band_tight/README.md`)
| Metric | Healthy for v4 | v4 at epoch 29 | Met |
|---|---|---|---|
| `train/rankme_queue` | Clearly above v3 (9.6), ideally 12 to 20 | 11.9 (epoch mean), 12.5 last log | **Yes**, at the low end |
| `train/top_eig_share` | Below v3 (0.24), around 0.15 to 0.20 | 0.19 | **Yes** |
| `train/band_glob`, `band_slow` | Higher than v3, falling over the run | 0.009 / 0.006, falling from 0.049 / 0.037 | **Yes** |
| `train/repr_loss` | Within about 20% of v3 | +19% | **Yes**, just |
| `train/slow_loss` | Similar to v3, below 0.1 after epoch 10 | 0.050 (v3 0.042) | **Yes** |
| `train/pooled_std` | Stable, not falling toward 0 | 0.75 to 0.77 | **Yes** |

### Per-epoch values (train = mean of 17 logs; val = end of epoch)
| Ep | train loss | train repr | train slow | train band_glob | train band_slow | train pooled_std | train rankme_q | train top_share | val loss | val repr | val tok | val slow | val pooled_std | v3 train rankme_q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 3.027 | 0.587 | 0.362 | 0.0422 | 0.0371 | 0.242 | 27.3* | 0.409 | 3.919 | 0.419 | 0.162 | 1.144 | 0.169 | 20.5* |
| 2 | 1.093 | 0.216 | 0.237 | 0.0491 | 0.0183 | 0.686 | 6.2 | 0.409 | 3.419 | 0.172 | 0.191 | 1.153 | 0.232 | 5.9 |
| 4 | 0.734 | 0.142 | 0.123 | 0.0457 | 0.0089 | 0.854 | 6.5 | 0.380 | 3.437 | 0.123 | 0.209 | 1.091 | 0.234 | 5.9 |
| 6 | 0.576 | 0.111 | 0.094 | 0.0358 | 0.0088 | 0.832 | 7.6 | 0.353 | 3.356 | 0.102 | 0.211 | 1.067 | 0.221 | 6.8 |
| 8 | 0.466 | 0.094 | 0.075 | 0.0274 | 0.0076 | 0.804 | 8.6 | 0.304 | 3.430 | 0.089 | 0.220 | 1.061 | 0.205 | 7.8 |
| 10 | 0.383 | 0.079 | 0.065 | 0.0202 | 0.0078 | 0.783 | 9.7 | 0.274 | 3.213 | 0.081 | 0.205 | 1.054 | 0.204 | 8.5 |
| 14 | 0.287 | 0.061 | 0.057 | 0.0132 | 0.0065 | 0.764 | 11.0 | 0.225 | 3.142 | 0.059 | 0.205 | 1.050 | 0.187 | 9.1 |
| 18 | 0.241 | 0.050 | 0.054 | 0.0104 | 0.0060 | 0.747 | 11.7 | 0.199 | 3.108 | 0.047 | 0.206 | 1.050 | 0.185 | 9.4 |
| 22 | 0.213 | 0.042 | 0.050 | 0.0095 | 0.0059 | 0.767 | 11.8 | 0.191 | 2.970 | 0.043 | 0.195 | 1.043 | 0.192 | 9.5 |
| 26 | 0.205 | 0.039 | 0.052 | 0.0091 | 0.0058 | 0.763 | 11.9 | 0.186 | 2.999 | 0.040 | 0.199 | 1.048 | 0.191 | 9.6 |
| 29 | 0.201 | 0.038 | 0.050 | 0.0091 | 0.0059 | 0.769 | 11.9 | 0.187 | 2.968 | 0.039 | 0.196 | 1.045 | 0.192 | 9.6 |

\*Includes the random-initialisation value at the first step.

---

## 6. Val loss compared with v3

![Val loss](pooled_slow_svreg_v4_results/figures/fig3_val_loss.png)

*Figure 3. Val total loss and val prediction loss per epoch, v3 and v4.*

| Weighted val term, epoch 29 | v3 | v4 | Change |
|---|---|---|---|
| 10 · svreg_tok | 2.091 | 1.964 | -0.127 |
| 0.5 · slow_loss | 0.528 | 0.523 | -0.005 |
| 2 · repr_loss | 0.068 | 0.078 | +0.010 |
| 10 · svreg_glob | 0.028 | 0.036 | +0.008 |
| 5 · band_glob + 5 · band_slow | 0.212 | 0.367 | +0.155 |
| **Total** | **2.926** | **2.968** | **+0.042** |

- The val loss is almost the same in both runs (2.93 against 2.97). v4 has a higher band term because its target is stricter, and a lower token-floor term because it keeps slightly more spread inside a single trajectory (val `tok_between_std` 0.58 against 0.55).
- As in the v3 report, the val loss is measured on unshuffled, noisy single-trajectory batches and is not a measure of feature quality. The probes in section 7 are.

---

## 7. Evaluation

### Protocol
- Frozen encoder from the final checkpoint `ConvEncoder_29.pth` (no val-based checkpoint selection, same rule as all earlier runs). Features: (128, 14, 14) mean-pooled to 128-d, no input noise, all windows at stride 1, bf16 autocast (`amp: true`, same as v3; v2 and VICReg in fp32).
- **Official (score.py protocol):** StandardScaler on features and labels; Ridge with λ ∈ {1e-3, 1e-2, 0.1, 1, 10, 100} and kNN (Euclidean, uniform) with k ∈ {5, 10, 20, 50}, each selected on val; test evaluated once.
- **eval_probe.py (secondary):** SGD linear head and a 56-setting kNN grid; also reports per-trajectory averaged predictions.

### Results, score.py protocol
| Probe | Split | α | ζ | Mean | Selected | v3 mean (α / ζ) | v2 mean | VICReg mean |
|---|---|---|---|---|---|---|---|---|
| Ridge | val | 0.017 | 0.255 | **0.136** | λ = 0.001 | 0.148 (0.013 / 0.283) | 0.202 | 0.259 |
| Ridge | **test** | **0.032** | **0.281** | **0.156** | | 0.153 (0.034 / 0.271) | 0.203 | 0.271 |
| kNN | val | 0.029 | 0.317 | **0.173** | k = 5 | 0.199 (0.018 / 0.379) | 0.251 | 0.241 |
| kNN | **test** | **0.032** | **0.405** | **0.218** | | 0.235 (0.026 / 0.443) | 0.297 | 0.307 |
| Train mean | val / test | | | 0.815 / 0.861 | | | | |

Per-target comparison across all four runs (score.py, test):

| Test | VICReg α / ζ | v2 α / ζ | v3 α / ζ | v4 α / ζ |
|---|---|---|---|---|
| Linear | 0.098 / 0.444 | **0.028** / 0.378 | 0.034 / **0.271** | 0.032 / 0.281 |
| kNN | 0.124 / 0.491 | **0.009** / 0.586 | 0.026 / 0.443 | 0.032 / **0.405** |

- **ζ improves on val for both probes and on test for kNN.** Linear test ζ is the one number that does not follow (0.271 to 0.281).
- **α is roughly flat.** Linear α is slightly better on test (0.034 to 0.032) and slightly worse on val (0.013 to 0.017); kNN α is slightly worse on both splits (test 0.026 to 0.032). The expected small α cost appeared, mostly in kNN.
- **The val-to-test gap grew for the linear probe:** v4 goes from 0.136 val to 0.156 test (+0.020), against +0.005 for v3. All of it is in ζ (0.255 to 0.281). For kNN, v4's gap (0.173 to 0.218, +0.045) is similar to v3's (+0.036).
- kNN now selects k = 5 instead of k = 10: neighbourhoods in v4 feature space are more informative at short range.

Val grids (mean MSE):

| λ | 0.001 | 0.01 | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|---|---|
| **v4** | **0.136** | 0.136 | 0.139 | 0.155 | 0.176 | 0.196 |
| v3 | **0.148** | 0.148 | 0.153 | 0.177 | 0.211 | 0.243 |
| v2 | **0.202** | 0.205 | 0.217 | 0.230 | 0.247 | 0.269 |
| VICReg | 0.259 | 0.259 | 0.259 | **0.259** | 0.259 | 0.270 |

| k | 5 | 10 | 20 | 50 |
|---|---|---|---|---|
| **v4** | **0.173** | 0.180 | 0.193 | 0.207 |
| v3 | 0.200 | **0.199** | 0.208 | 0.230 |
| v2 | 0.262 | **0.251** | 0.258 | 0.277 |
| VICReg | 0.250 | **0.241** | 0.251 | 0.273 |

v4 is better than v3 at every λ and every k on val, and the gap widens with stronger regularisation (λ = 100: 0.196 against 0.243). The useful information is now in larger directions that survive heavy shrinkage.

### How much of the v3-to-v4 difference is noise
Val has 24 trajectories and test 26, and α and ζ are constant within a trajectory, so the effective sample size is small. A paired bootstrap over trajectories (5,000 resamples, seed 42, models fitted once on train with the selected λ and k; `scripts/bootstrap_v3_v4.py`):

| Split, probe | v3 | v4 | v4 - v3 | 95% interval | Share of resamples where v4 is better | Trajectories where v4 is better |
|---|---|---|---|---|---|---|
| val, linear | 0.148 | 0.136 | -0.012 | [-0.041, +0.015] | 79% | 13 of 24 |
| val, kNN | 0.199 | 0.173 | -0.026 | [-0.057, +0.001] | 97% | 16 of 24 |
| test, linear | 0.153 | 0.156 | +0.004 | [-0.020, +0.027] | 40% | 13 of 26 |
| test, kNN | 0.235 | 0.218 | -0.017 | [-0.053, +0.018] | 82% | 14 of 26 |

Only the val kNN gain is close to clear. The linear differences in either direction (-0.012 on val, +0.004 on test) are well inside the noise. This interval covers only the choice of evaluation trajectories, not training randomness (one seed per run), so the true uncertainty is larger.

### Results, eval_probe.py (secondary, not official)
| Probe | v4 val / test | v3 val / test | v2 val / test | VICReg val / test |
|---|---|---|---|---|
| SGD linear (lr 1e-2, wd 0) | 0.183 / **0.175** | 0.225 / 0.194 | 0.259 / 0.284 | 0.262 / 0.270 |
| kNN (k 10, cosine, distance-weighted) | 0.164 / **0.197** | 0.190 / 0.208 | 0.242 / 0.276 | 0.227 / 0.338 |
| SGD linear, averaged per trajectory | 0.103 / **0.088** | 0.145 / 0.108 | 0.179 / 0.194 | / 0.168 |
| kNN, averaged per trajectory | 0.066 / **0.083** | 0.091 / 0.101 | 0.143 / 0.162 | / 0.147 |

v4 leads on every secondary number, on both splits. The SGD head now gets closer to closed-form ridge (test 0.175 against 0.156; v3 0.194 against 0.153) because the standardised features are better conditioned (condition number 1.3e7 against 2.4e7). The score.py number remains the one to report.

---

## 8. Feature diagnostics

Computed on the saved eval features with `scripts/eval_analysis.py` (v3 report) and `v3_band/scripts/analysis/check_v2_features.py --num_slow 32`; v2 and VICReg values are from the v3 report.

| Diagnostic (pooled eval features) | v4 | v3 | v2 | VICReg |
|---|---|---|---|---|
| RankMe, train / val / test | **14.0 / 13.5 / 13.6** | 11.2 / 11.0 / 11.2 | 4.8 / 4.7 / 5.0 | 31.7 / 34.3 / 30.7 |
| Variance in top 1 / top 2 PCs (train) | 29% / **43%** | **27%** / 46% | 77% / 94% | 82% / 91% |
| PCs for 90% / 99% of variance (train) | **7 / 10** | 6 / 9 | 2 / 4 | 2 / 19 |
| Dead dimensions (std < 1e-3) | 0 / 128 | 0 / 128 | 0 / 128 | 0 / 128 |
| Per-channel std, min / median / max | 0.20 / 0.73 / 2.82 | 0.13 / 0.74 / 3.36 | 0.11 / 1.00 / 10.5 | 0.017 / 0.053 / 0.167 |
| Condition number, standardised features | 1.3e7 | 2.4e7 | 9e8 | 1.2e5 |
| Between-trajectory share of variance, train / val / test | 57% / 58% / 58% | 58% / 60% / 58% | 89% / 90% / 87% | 59% / 49% / 62% |
| Between-trajectory share, slow block / rest (train) | 61% / 56% | 69% / 53% | 96% / 87% | 59% / 59% |
| Slow block RankMe / top-direction share | **11.2** / 35% | 9.1 / **30%** | 2.3 / 95% | 7.4 / 83% |
| Pooled std over 8 random / 8 consecutive windows | 0.77 / 0.16 | 0.89 / 0.16 | 1.40 / 0.13 | 0.054 / 0.013 |

![Feature spectrum](pooled_slow_svreg_v4_results/figures/fig4_feature_spectrum.png)

*Figure 4. Eigenvalue spectrum of the pooled train features (left, first 40 PCs) and cumulative variance (right).*

### The spectrum: variance moved from PCs 2 to 4 into PCs 7 to 10
Share of raw variance in each of the first 10 principal components (train features):

| PC | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| v4 | 29.3% | 14.0% | 12.9% | 12.2% | 9.2% | 7.8% | **5.7%** | **4.3%** | **2.2%** | **1.6%** |
| v3 | 27.0% | 19.5% | 18.5% | 15.3% | 8.5% | 7.1% | 2.0% | 1.2% | 0.4% | 0.3% |

- PCs 7 to 10 hold 13.8% of the variance in v4 against 3.9% in v3. This is the effect the tighter band was meant to have: directions that v3 left at a fraction of a percent are now a few percent each.
- PC 1 (α, between-trajectory) is slightly larger, not smaller (29% against 27%). The band takes variance from PCs 2 to 4, which were already similar in size, and moves it down the spectrum.
- Beyond PC 10 the spectrum still falls steeply (PC 11 0.5%, PC 12 0.1%), so RankMe reaches 14 rather than the 20 or more the plan hoped for.

### Why RankMe rose by 25% and not 2x
On the v4 features, the penalty at [0.8, 1.3] is 0.013 (logged final `band_glob` 0.009 to 0.010), and 62% of random directions are inside the band (`scripts/band_penalty.py`, seed 42):

| Band range | Penalty on v3 features (all 128 / slow 32) | Penalty on v4 features (all 128 / slow 32) | Share of random directions inside, v3 / v4 |
|---|---|---|---|
| [0.7, 1.5] | 0.0059 / 0.0044 | 0.0036 / 0.0036 | 78% / 82% |
| [0.8, 1.3] | 0.0171 / 0.0136 | 0.0129 / 0.0119 | 57% / 62% |

| Equal directions k | 4 | 6 | 8 | 11 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|
| Penalty at [0.7, 1.5] | 0.015 | 0.006 | 0.003 | 0.001 | 0.0003 | 0.0001 | 0.0000 |
| Penalty at [0.8, 1.3] | 0.034 | 0.017 | 0.010 | 0.005 | 0.002 | 0.0007 | 0.0003 |

- The v4 run ends at a penalty that corresponds to about 8 equal directions under the new range, far from the 24 to 32 where it would be satisfied. The band therefore did not run out of gradient as it did in v3; it was still pushing at the end of training.
- The spectrum stopped where the band's pull is balanced by the prediction and slowness terms. Both of those got worse (prediction +19%, slowness +20%), which is the signature of the band competing with them, not of the band being satisfied.
- The tighter range reduced the penalty on its own features by only 25% (0.017 on the v3 features to 0.013 on v4). With weight 5.0, the band's gradient is not large enough to overcome the prediction loss's preference for a few large directions. Further spreading would need a larger `lam_band_*` at this range, which was not tested.

### Where ζ lives now
| Ridge on standardised PCs, val | v4 α | v4 ζ | v3 α | v3 ζ | v2 ζ |
|---|---|---|---|---|---|
| All 128 dims | 0.017 | **0.255** | 0.013 | 0.283 | 0.393 |
| Top 4 PCs only | 0.067 | **0.587** | 0.053 | 0.801 | 0.748 |
| Top 8 PCs only | 0.059 | **0.457** | 0.045 | 0.570 | 0.671 |
| Top 16 PCs only | 0.036 | **0.399** | 0.031 | 0.501 | 0.518 |
| Top 32 PCs only | 0.025 | **0.351** | 0.023 | 0.410 | 0.461 |
| PCs 2..128 only (top PC removed) | 0.740 | 0.271 | 0.877 | 0.296 | 0.372 |

- **ζ has moved into the larger directions.** With only the top 4 standardised PCs, val ζ is 0.587 in v4 against 0.801 in v3; with the top 8 it is 0.457 against 0.570. This is the clearest evidence that the tighter band worked as intended: the ζ signal now lives in directions with several percent of the variance, which is why kNN (which cannot use tiny directions) improved most.
- In the raw features, PC 2 (14% of the variance) has single-direction ζ R² 0.14, PC 4 (12%) 0.10 and PC 6 (8%) 0.18. In v3 the strongest ζ directions were PC 5 (8.5%, R² 0.18) and PC 6 (7.1%, 0.10).
- PC 1 is still α (standardised R² 0.80, v3 0.86) and mostly between-trajectory (86%).

### The slow block
| Slow block (last 32 channels) | v4 | v3 |
|---|---|---|
| RankMe / top-direction share | **11.2** / 35% | 9.1 / 30% |
| Top direction: R² α / R² ζ | 0.36 / 0.03 | 0.48 / 0.01 |
| Best ζ direction (share of block variance, R² ζ) | **direction 5 (8%), 0.45** | direction 4 (13%), 0.17 |
| Ridge on the slow block only: α / ζ / mean (val) | 0.028 / 0.371 / 0.199 | 0.026 / 0.378 / 0.202 |

The slow block has more directions of similar size and now contains a single direction that explains 45% of the ζ variance on its own (v3's best: 17%). Ridge on the slow block alone is unchanged (0.199 against 0.202), so the improvement in the full-feature probes comes from the other 96 channels as much as from the slow block.

### kNN and whitening
| kNN, val | v4 α | v4 ζ | v4 mean | v3 mean |
|---|---|---|---|---|
| score.py style (standardised features) | 0.029 | 0.317 | **0.173** | 0.199 |
| PCA-whitened top 8 PCs | 0.034 | 0.364 | 0.199 | 0.204 |
| PCA-whitened top 16 PCs | 0.026 | **0.265** | **0.145** | 0.211 |
| PCA-whitened top 32 PCs | 0.020 | 0.298 | 0.159 | 0.186 |

Whitening the top 16 PCs improves v4 kNN from 0.173 to 0.145, a much larger gain than in v3 (where whitening never beat 0.186). The ζ-carrying directions in v4 sit in PCs 2 to 16, which are now large enough to whiten reliably but still smaller than PC 1 in Euclidean distance. This is a diagnostic only: score.py uses standardised, not whitened, features.

---

## 9. Side-by-side

| | VICReg | v2 | v3 | v4 |
|---|---|---|---|---|
| Anti-collapse term | 40·std + 2·cov on tokens | 10·tok floor + 10·pooled floor + 0.5·slowness (16 ch) | v2 + 5·band(128) + 5·band(slow, 32 ch), range [0.7, 1.5] | v3 with range **[0.8, 1.3]** |
| score.py receipt | `file 118ebfd61b11` | `file fc5aa59ee40f` | `file 4df99cee9399` | `file 1ea37f2079cb` |
| **score.py linear, val / test** | 0.259 / 0.2708 | 0.202 / 0.2027 | 0.148 / **0.1528** | **0.136** / 0.1564 |
| Linear test α / ζ | 0.098 / 0.444 | **0.028** / 0.378 | 0.034 / **0.271** | 0.032 / 0.281 |
| **score.py kNN, val / test** | 0.241 / 0.3073 | 0.251 / 0.2973 | 0.199 / 0.2347 | **0.173 / 0.2182** |
| kNN test α / ζ | 0.124 / 0.491 | **0.009** / 0.586 | 0.026 / 0.443 | 0.032 / **0.405** |
| eval_probe linear / kNN test | 0.270 / 0.338 | 0.284 / 0.276 | 0.194 / 0.208 | **0.175 / 0.197** |
| RankMe (train features) | **31.7** | 4.8 | 11.2 | 14.0 |
| PCs for 90% / 99% variance | 2 / 19 | 2 / 4 | 6 / 9 | **7** / 10 |
| Top-direction share | 82% | 77% | **27%** | 29% |
| Between-trajectory variance share | 59% | 89% | 58% | 57% |
| Final prediction loss, val | | **0.027** | 0.034 | 0.039 |
| Final val loss | 3.35 | 3.90 | **2.93** | 2.97 |
| GPU-hours / peak memory | about 9.6 / 14.95 GB (nvidia-smi) | **9.45** / 13.35 GB | 9.61 / 13.36 GB | 9.60 / 13.35 GB |

All four runs used the same data, model, optimiser, schedule, seed and evaluation protocol, so differences in probe results are attributable to the anti-collapse term (and, between v3 and v4, to the band range alone).

---

## 10. Did the change help?

### Against the expectations set before the run
| Expectation (`v4_band_tight/README.md`) | Result | Met |
|---|---|---|
| Band pushes about 3x harder | Penalty on the same (v3) features 3x higher; logged `band_glob` 2x higher early, 1.7x at the end | **Yes** |
| About 2x more directions spread evenly | RankMe 11.2 to 14.0 (+25%); PCs 7 to 10 hold 14% of the variance instead of 4% | Partly |
| Lower ζ on both probes | Val: yes on both (linear 0.283 to 0.255, kNN 0.379 to 0.317). Test: kNN yes (0.443 to 0.405), linear no (0.271 to 0.281) | Mostly |
| Further kNN gain | Val -13%, test -7% | **Yes** |
| Small loss on α | kNN α 0.026 to 0.032 (test), linear α flat | **Yes**, as expected |

### Verdict
The tighter band moved the ζ information into larger directions (top-8-PC ζ 0.570 to 0.457) and kept the band active for the whole run, which is what it was designed to do. This shows up clearly in kNN and in every val number. The linear probe on test does not improve, and the val and test linear differences against v3 are both inside the trajectory sampling noise. The net effect is a modest improvement, mostly for kNN, at a small cost in α and prediction loss.

---

## 11. Recommendation: submit v4

The rule set before the run was: submit whichever of v3 and v4 has the lower **val** score.py mean, linear first, then kNN, and do not choose on test.

| score.py val mean | v3 | v4 | Lower |
|---|---|---|---|
| Linear | 0.148 | **0.136** | v4 |
| kNN | 0.199 | **0.173** | v4 |

**v4 wins on both val probes, so v4 is the submission.**

Points to be aware of:
- **Linear test is 0.004 worse than v3 (0.1564 against 0.1528).** That difference is well within the bootstrap interval ([-0.020, +0.027]), and choosing v3 because of it would mean selecting on test, which the rule forbids. If the leaderboard reports only the linear test number, v4 and v3 are statistically indistinguishable on it; v4 is clearly better on kNN.
- **Both runs are single-seed.** The ranking of v3 and v4 on linear could reverse with another seed. There is no time for additional seeds before the deadline (each run takes about 9.6 A100-hours plus queue time).
- **Everything else needed for submission is ready:** the v4 encoder (`ConvEncoder_29.pth`, 2.06M parameters), the score.py input `pooled-slow-svreg-v4.npz` (file hash `1ea37f2079cb`) and the receipt above. The submission uses the same code as v3 plus two config values, which can be committed as `configs/train_activematter_pooled_slow_svreg_v4.yaml` from `v4_band_tight/pooled_slow_svreg_v4.diff`.

### After the deadline
1. Additional seeds for v3 and v4 to separate the band range from training noise.
2. `lam_band_glob` / `lam_band_slow` above 5.0 at [0.8, 1.3]: the band was still active at the end of v4, so a larger weight now has a gradient to scale, unlike at [0.7, 1.5].
3. Ablations to explain the v3 changes (`lam_band_slow=0`, `num_slow=16`), as listed in the v3 report.

---

## 12. Caveats

- Single seed (42), single run, final-epoch checkpoint. cuDNN is not deterministic.
- v3 was resumed after a preemption (random-number state not restored), v4 was not. The two runs therefore differ in data order and random directions after epoch 9, in addition to the band range.
- Val and test hold only 24 and 26 trajectories. The bootstrap intervals in section 7 cover the choice of evaluation trajectories only, not training randomness.
- v3 and v4 features were extracted with bf16 autocast; v2 and VICReg in fp32.
- `rankme_queue` and `top_eig_share` during training are computed on the roughly 270 (train) or 490 (val) pooled rows available in each step. Val training metrics come from unshuffled batches and are not comparable to train values.
- The equal-direction band analysis in section 8 ignores the finite number of rows and unequal directions; it explains the order of magnitude, not exact values.
- The LR-warmup and grad-accumulation issues of the team baseline are present, as in all earlier runs.

---

## Files

| Path | Contents |
|---|---|
| `pooled_slow_svreg_v4_results/figures/` | Figures 1 to 4 |
| `pooled_slow_svreg_v4_results/scripts/plots_v4.py` | Figures 1 to 4 (reads the v4 data folder and the v3 report's data folder) |
| `pooled_slow_svreg_v4_results/scripts/bootstrap_v3_v4.py` | Paired trajectory bootstrap of the v4 - v3 score.py difference (section 7) |
| `pooled_slow_svreg_v4_results/scripts/band_penalty.py` | Band penalty of saved features at both ranges, and the equal-direction table (section 8) |
| `pooled_slow_svreg_v4_results/data/eval_analysis.json` | score.py re-run and feature diagnostics for v3 and v4 (`pooled_slow_svreg_v3_results/scripts/eval_analysis.py`) |
| `pooled_slow_svreg_v4_results/data/pssv4_checks.txt`, `.json` | Output of `check_v2_features.py --num_slow 32` on the v4 features |
| `pooled_slow_svreg_v4_results/data/hist_v4.json`, `stats_v4.json` | W&B history and system stats of the v4 run (`pooled_slow_svreg_v3_results/scripts/parse_wandb.py`) |
| `pooled_slow_svreg_v4_results/data/band_penalty.txt`, `bootstrap_v3_v4.txt` | Outputs of the two new scripts |
| `..\v4_results\` | Raw run outputs: training log `jepa-72884.out`, eval log `eval-v4-74154.out`, receipt `pooled-slow-svreg-v4.txt`, `results.json`, `meta.json`, features |
| `..\v4_band_tight\` | v4 rationale (`README.md`), config and diffs |
