# Pooled Slow SVReg v3: changes from v2 and training results

**Run:** `active_matter-4frames-cnn-jepa-pooled-slow-svreg-v3` · Slurm jobs 64877 (epochs 0 to 8) and 69680 (resumed, epochs 9 to 29) · W&B offline runs `20261207_235451` and `20261210_041114`
**Commit:** `bd4ca0d` · **Trained:** 2026-12-07 to 2026-12-10 · **Seed:** 42

This document covers the training run only: what changed from v2, and what the training logs show. Probe results (linear and kNN on α and ζ) will be reported separately once the frozen-encoder evaluation has been run.

Sources: the Slurm log `jepa-69680.out`, the two W&B offline run folders, and the run config `train_activematter_pooled_slow_svreg_v3.yaml`. v2 values come from the v2 W&B run. Figures and the scripts that produced them are in `pooled_slow_svreg_v3_results/`.

---

## 1. Summary

- **No collapse.** The token floor, pooled floor and both new band terms are all satisfied within the first epochs and stay satisfied for the whole run.
- **The new band spreads the pooled features over more directions.** The share of pooled variance in the top direction fell from 0.45 to 0.24, and the RankMe of the pooled rows seen in each step rose from about 6 to about 10. The pooled feature scale stopped growing (`pooled_std` about 0.87, against 1.43 at the end of v2), which means no single direction is allowed to dominate.
- **This came at a cost in prediction and slowness.** Final prediction loss is about 25% higher than v2 (val 0.034 against 0.027), and the slowness ratio is about 7x higher (train 0.042 against 0.006), so the features vary more within a trajectory.
- **The late val-loss rise seen in v2 is gone.** v3's val loss falls to 2.93, against v2's rise from 3.41 to 3.90 after epoch 10. This is a consequence of the weaker slowness and does not by itself indicate better features.
- **Compute is unchanged:** 9.61 A100-hours (v2: 9.45), 13.36 GB peak memory, about 1.5% slower per step.

---

## 2. Changes from v2

v3 keeps everything from v2 (data, model, optimiser, schedule, seed, token floor, pooled floor and slowness term) and adds a **relative band** on the pooled features, plus a wider slow block.

### Why
In v2 the pooled features were dominated by a few very large directions. v2's pooled floor is an absolute threshold (every random direction must have std above 0.5). Once one direction is very large, almost every random direction clears that threshold through it, so the floor puts no pressure on the rest of the spectrum. The slow block (last 16 pooled channels) was likewise concentrated in essentially one direction. v3 adds a term that measures each direction relative to the average direction, so a single dominant direction is penalised regardless of the overall scale.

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

The band weights and range were chosen from a CPU test on synthetic data (`v3_band/tests/collapse_test_2factor.py`), where 5.0 with the range 0.7 to 1.5 kept a weak second factor best among the settings tried.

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
| Data | The Well `active_matter`, 11 channels, 224x224, 4-frame context, next 4 frames as target, Gaussian input noise std 1.0 (train and val loaders); 12,950 train / 1,776 val windows |
| Model | `ConvEncoder` [16, 32, 64, 128, 128], res blocks [3, 3, 3, 9, 3] (2.06M parameters) + 2D conv predictor; 2.86M total |
| Optimisation | 30 epochs, micro-batch 8, 32 accumulation steps (global 256), LR 1e-3 cosine to 1e-6, weight decay 0.05 |
| Hardware | 1x NVIDIA A100-SXM4-40GB, account `ds_ga_1008_002-2026fa` |

All of these match v2. The known LR-warmup and grad-accumulation issues of the team baseline are present in both runs.

### Preemption and resume
- Job 64877 trained epochs 0 to 8 and was stopped near the end of epoch 9. The last checkpoint (`last.pt`) was from the end of epoch 8.
- Job 69680 logged `resumed from .../last.pt, starting at epoch 9` and ran epochs 9 to 29 in one process. Model, optimizer, LR scheduler and the GPU-hour counter were restored from the checkpoint.
- For the analysis, the 16 train logs of the interrupted epoch 9 from the first job are dropped and the two W&B runs are joined, giving 17 train logs per epoch and 30 val points. All curves are continuous across the join (dotted line in Figure 1).

---

## 4. Compute

| Item | v3 | v2 |
|---|---|---|
| GPU-hours (counted in the checkpoint) | 9.61 A100-hours | 9.45 |
| Wall-clock incl. the interrupted epoch | 9 h 53 min (3 h 10 min + 6 h 44 min) | 9 h 27 min |
| Time per epoch | 19.2 min | 18.9 min |
| Minutes per 100 micro-batches | 1.122 | 1.105 |
| Peak memory (PyTorch allocator) | 13.36 GB | 13.35 GB |
| GPU memory (nvidia-smi level) | 15.13 GB of 40 GB | 15.08 GB |
| GPU utilisation | median 100% | median 100% |
| Energy | 2.2 kWh | 2.0 kWh |

The band adds a few small matrix products per step and costs about 1.5% in speed and nothing in memory. About 0.28 GPU-hours spent on the interrupted epoch are not included in the GPU-hour count but are included in the energy figure.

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

The logged totals match the objective exactly (last train log: 2·0.0327 + 10·0.0022 + 10·0.0001 + 0.5·0.0464 + 5·0.0058 + 5·0.0041 = 0.1612).

### Epochs 0 to 4: floors switch on, the pooled scale is held back
- The token and pooled floors are met in the first one to two epochs, on the same curves as v2.
- The difference from v2 is the pooled scale. In v2, `pooled_std` passed 1.0 during epoch 0 and kept rising to 1.43. In v3 it rises more slowly to about 0.85 by epoch 3 and then stays between 0.84 and 0.88 for the rest of the run. The band makes growth along a single direction costly, so the large directions stop growing.
- `rankme_queue` starts at 88 (random initial features) and drops to about 6 by epoch 3 as the encoder organises its features.

### Epochs 4 to 15: the spectrum spreads out
- `band_slow` drops by a factor of 4 between epochs 4 and 6 (0.015 to 0.007): the 32-channel slow block spreads its variance over several directions early. `band_glob` falls more gradually, from 0.022 at epoch 4 to 0.007 at epoch 15.
- Over the same period `rankme_queue` rises from 5.9 to 9.2 and `top_eig_share` falls from 0.39 to 0.27. Both level off after epoch 15, at about 9.5 to 10.2 and 0.24 to 0.26.
- Neither band term goes to zero. A small residual (0.005 and 0.004) remains, which indicates the band stays active without dominating the loss.

![Spectrum monitors](pooled_slow_svreg_v3_results/figures/fig2_spectrum_monitors_training_only.png)

*Figure 2. Effective rank and top-direction share of the pooled rows in each step. Train batches are shuffled; val batches are 8 consecutive windows of one trajectory, so val values are lower-rank by construction.*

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

- In v2 the val loss reached its minimum at epoch 10 and then rose to 3.90. The rise came entirely from the token floor, measured on val batches that hold 8 consecutive windows of a single trajectory (the val loader is not shuffled). As v2 became more constant along each trajectory, the spread inside those batches shrank and the floor penalty grew.
- In v3 the token-floor term stays flat at about 0.21, and the val loss falls to 2.90 to 2.95 from epoch 15 onward.
- Figure 4 shows why. v3 keeps more spread between consecutive windows of one trajectory: val `tok_between_std` is 0.55 at epoch 29 against 0.45 for v2, and val `pooled_std` is 0.21 against 0.18. This matches the weaker slowness in section 5.
- Because both val curves are measured on unshuffled, noisy single-trajectory batches, the lower v3 val loss reflects this difference in within-trajectory variation and should not be read as a direct measure of feature quality or used to select a checkpoint.

![Spread, v2 vs v3](pooled_slow_svreg_v3_results/figures/fig4_spread_v2_vs_v3.png)

*Figure 4. Spread between the clips of a micro-batch, v2 (grey) and v3 (blue/orange).*

---

## 7. Effect of each change on training

The three changes were made in one run, so their effects cannot be fully separated from these logs. The table summarises what the curves indicate.

| Change | Observed in training |
|---|---|
| Band on all 128 pooled channels | Top-direction share down to 0.24, effective rank of the pooled rows up to about 10, pooled scale held at about 0.87 instead of growing. The band term stays small but nonzero. |
| Band on the slow block | The slow block spreads its variance over several directions within the first 6 epochs (`band_slow` drops 4x between epochs 4 and 6). |
| Slow block widened from 16 to 32 channels | Together with the slow-block band, the most likely cause of the weaker slowness (ratio 0.042 against 0.006 in v2). |
| All three together | Prediction loss about 25% higher than v2; val loss no longer rises late in training; no change in compute. |

Ablations that isolate each change are listed in `v3_band/STEPS.md` section 5 (`-globonly`: no slow-block band; `-soft`: weaker band; `-beta0`: no slowness term).

---

## 8. Caveats

- Single seed (42), single run.
- The resume restored model, optimizer and scheduler, but not the random-number state, so the data order and random directions after epoch 9 differ from an uninterrupted run. cuDNN is also not deterministic.
- `rankme_queue` and `top_eig_share` are computed on the roughly 270 (train) or 490 (val) pooled rows available at each step, not on a full dataset pass. Val values come from unshuffled single-trajectory batches and are not comparable to train values.
- The LR-warmup and grad-accumulation issues of the team baseline are present, as in v2 and VICReg.

---

## Files

| Path | Contents |
|---|---|
| `pooled_slow_svreg_v3_results/figures/` | Figures 1 to 4 |
| `pooled_slow_svreg_v3_results/scripts/parse_wandb.py` | Reads the W&B offline `.wandb` files into JSON |
| `pooled_slow_svreg_v3_results/scripts/train_analysis.py` | Joins the two run segments and prints all tables above |
| `pooled_slow_svreg_v3_results/scripts/plots_train.py` | Draws the figures (`--no-eval-refs` for Figure 2 as shown here) |
| `pooled_slow_svreg_v3_results/data/train_analysis.txt` | Full per-epoch output of `train_analysis.py` |
