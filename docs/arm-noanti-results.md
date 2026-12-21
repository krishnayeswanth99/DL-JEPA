# Results: no-anti-collapse control arm

Step-1 diagnosis arm (the "none" column of the comparison table). Config
`configs/train_activematter_noanti.yaml` equals the official
`train_activematter_fall26.yaml` with the anti-collapse coefficients zeroed
(`std_coeff: 0`, `cov_coeff: 0`); everything else identical [code: config
diff]. The loss is the brief’s eq. (1) with lambda = 0: `2 x MSE` between
predicted and target embeddings [code: model.py:145-149].

## Run identity

- Cluster job 55941, state COMPLETED; 1 x A100 40GB, partition c12m85-a100-1,
  account ds_ga_1008_002-2026fa; node b-19-92 [sacct].
- Zero preemptions: `restart 0` in the log, no `resumed` lines [log 55941].
- Start 2026-12-04T03:11:41, end 2026-12-04T12:50:29, elapsed 09:38:48;
  the cluster clock is UTC (verified with `date` on the node) [sacct, log].
- Seed 42 (random / numpy / torch; dataloader workers derive from
  torch.initial_seed) [log].
- Precision: FP32, no mixed precision, deliberately: all four arms share
  precision so the criterion stays the only variable [code].
- Model: ConvEncoder 2,056,304 params + ConvPredictor 801,664 params
  [log], well under the brief’s 100M limit.

## Batch geometry

12,950 training block pairs; batch 8 with drop_last gives 1,618 batches per
epoch; gradient accumulation 32 x 8 holds the effective global batch at 256
(~50 optimizer updates per epoch); 222 validation batches per epoch;
30 epochs [log 55941].

## Validation loss (full series)

The loss is `sim_coeff x MSE = 2 x MSE` (no regularizer terms in this arm).

| epoch | val loss | epoch | val loss | epoch | val loss |
|-------|----------|-------|----------|-------|----------|
| 0 | 4.31e-4 | 10 | 3.59e-5 | 20 | 1.47e-7 |
| 1 | 4.56e-4 | 11 | 5.30e-6 | 21 | 1.66e-7 |
| 2 | 3.30e-4 | 12 | 1.89e-5 | 22 | 1.23e-7 |
| 3 | 9.19e-4 | 13 | 1.29e-5 | 23 | 7.25e-8 |
| 4 | 2.60e-4 | 14 | 1.01e-5 | 24 | 4.70e-8 |
| 5 | 1.36e-4 | 15 | 5.40e-6 | 25 | 3.32e-8 |
| 6 | 1.36e-4 | 16 | 2.20e-6 | 26 | 2.71e-8 |
| 7 | 2.65e-5 | 17 | 5.02e-6 | 27 | 2.63e-8 |
| 8 | 1.37e-4 | 18 | 4.67e-7 | 28 | 2.55e-8 |
| 9 | 5.06e-5 | 19 | 4.03e-7 | 29 | 2.70e-8 |

Full-precision values: `grep "val loss" logs/jepa-55941.out` [log].

## Diagnosis: scale collapse

A 7-order-of-magnitude decay of the prediction loss over 30 epochs, from
0.728 at the first batch to 2.70e-8 at the final val. With
lambda = 0, nothing penalizes a shrinking representation: the encoder’s
cheapest route to low prediction error is to map all inputs toward a small
region so that the predictor’s job becomes trivial; this is the trivial
solution the brief’s section 1 warns about. A loss this low means the encoder found
the prediction shortcut; it does not mean the dynamics became predictable.

Supporting evidence:

- **Determinism at init**: first-batch loss `0.728015124797821` is
  bit-identical across the 1-epoch smoke (job 55718, node b-10-193) and this
  run (node b-19-92): seed, weight init, and data order replay exactly
  [log 55718, 55941].
- **Train/val agreement at every epoch**: each epoch’s first training batch
  loss tracks the previous epoch’s validation loss to ~3 significant figures
  (epoch 1 opens at 4.32e-4, epoch 0’s val closed at 4.31e-4; the same holds
  through epoch 29). The trivial solution is a property of the objective
  itself: it shows up identically on training and validation windows
  [log 55941].
- **Within-epoch divergence on different hardware**: epoch-0 val loss differs
  between the smoke (4.80e-4) and this run (4.31e-4) despite the identical
  seed: cudnn benchmark-mode kernels accumulate differently across nodes.
  Init and data order replay exactly; the training dynamics past batch 0
  do not [log, sacct].
- **Curve shape**: smooth decay to a float32-floor (~2.6e-8) with
  non-monotonic early bumps (epoch-3 spike 9.19e-4) consistent with noise
  augmentation jostling a near-degenerate solution; a plateau at a
  physics-limited error never appears in the series [log, inferred].

## Frozen-encoder evaluation (2026-12-05)

Where this arm fails on the project’s own metric. The harness is Jett’s
`scripts/eval/eval_probe.py` (commit fdaf321, branch checkpoint-resume,
borrowed into the working tree for the run, not merged): frozen
ConvEncoder_29.pth, mean-pool of the (128, 14, 14) feature map to 128
dimensions per window. The two targets are the trajectory-constant
simulation parameters of the brief: alpha, the active dipole strength
(5 discrete values), and zeta, the steric alignment (9 discrete values,
45 parameter combinations across the dataset) [brief p.1-2]. Both are
z-scored with train-split statistics. Two readouts are fitted on the
train features with their settings chosen on val: a single linear
layer, trained by SGD over a grid of learning rates (lr) and weight
decays (wd), and kNN regression over a grid of k, distance metric, and
weighting. The harness also fits the linear readout in closed form:
a ridge regression, least squares with an L2 penalty, which solves
for the exact best weights in one matrix operation instead of gradient
steps [code: eval_probe.py]. No test features were extracted; this was
a diagnostic run [ls].

Compact scores as the harness prints them (collapse metrics and val MSE
averaged over both targets) [eval]:

| Encoder | RankMe (effective rank, of 128) | dims with std < 1e-3, of 128 | linear val MSE | kNN val MSE |
|---|---|---|---|---|
| random init | 24.6 | 0 | 0.306 | 0.257 |
| this arm e29 | 45.6 | 128 | 0.661 | 0.624 |

RankMe is the effective-rank score of Garrido et al. (2023), as computed
by the harness: it estimates how many directions the pooled feature cloud
spans, out of the 128 dimensions of the representation. The std column
counts the dimensions whose standard deviation across windows falls below
1e-3, meaning almost no variation. For the trained encoder all 128 fall
below that threshold because the whole cloud shrank together [eval].

Window-level validation MSE, per target (the mean column is the average
of the row’s alpha and zeta scores):

| Encoder, readout | alpha | zeta | mean of both | chosen settings |
|---|---|---|---|---|
| val floor (always predict 0) | 0.772 | 0.859 | 0.815 | none |
| random init, linear | 0.113 | 0.498 | 0.306 | lr 0.01, wd 0 |
| random init, kNN | 0.036 | 0.478 | 0.257 | k=10, euclidean |
| this arm e29, linear | 0.430 | 0.891 | 0.661 | lr 0.01, wd 0.1 |
| this arm e29, kNN | 0.511 | 0.738 | 0.624 | k=20, cosine |

Per-trajectory validation MSE, per target (each trajectory’s window
predictions averaged before scoring; the floor carries over from the
window-level table because averaging a constant prediction changes
nothing) [eval]:

| Encoder, readout | alpha | zeta | mean of both |
|---|---|---|---|
| random init, linear | 0.031 | 0.336 | 0.183 |
| random init, kNN | 0.003 | 0.307 | 0.155 |
| this arm e29, linear | 0.286 | 0.848 | 0.567 |
| this arm e29, kNN | 0.332 | 0.473 | 0.403 |

MSEs are val scores. The floor is the MSE of a readout that ignores the
encoder and always predicts the train-split mean label: 0, because the
labels are z-scored with train statistics. A probe only reads information
out of the encoder if it beats the floor. Predicting a constant misses
by the labels’ squared spread around that constant, so the floor is a
variance: 1.000 on train, the unit variance the z-scoring creates, and
0.815 on val, the spread of the 24 val trajectories around the train
mean, a little tighter than the train spread. Variance explained below
is therefore the standard 1 - MSE / Var, computed as 1 - MSE / floor
with the floor of the column the score comes from: 0.772 for alpha,
0.859 for zeta, 0.815 for the mean of both [eval].

Readings:

1. Training on the unregularized objective destroyed about two thirds of
   the readable signal. The random projection explains 62% of the val
   label variance by linear probe (1 - 0.306 / 0.815) and 68% by kNN
   (1 - 0.257 / 0.815); the trained encoder explains 19% (1 - 0.661 /
   0.815) and 23% (1 - 0.624 / 0.815).
2. The two parameters fared differently. At window level alpha keeps 44%
   by linear (1 - 0.430 / 0.772) and 34% by kNN (1 - 0.511 / 0.772);
   per trajectory it reaches 63% by linear (1 - 0.286 / 0.772) and 57%
   by kNN (1 - 0.332 / 0.772). Zeta lags at every level and readout. Its
   window-level linear score, 0.891, is worse than its own floor, 0.859:
   the readout adds error beyond predicting the mean. Window-level kNN
   explains 14% (1 - 0.738 / 0.859). Per trajectory the linear readout
   sits at the floor: 0.848, 1% explained (1 - 0.848 / 0.859). Only kNN
   with trajectory averaging recovers zeta at all: 0.473, 45% explained
   (1 - 0.473 / 0.859).
3. The random-init encoder was never trained and never saw a label. A
   probe on its frozen features still predicts alpha at 85% explained
   variance by linear (1 - 0.113 / 0.772) and 95% by kNN
   (1 - 0.036 / 0.772) at window level, and zeta at 42% by linear
   (1 - 0.498 / 0.859) and 44% by kNN (1 - 0.478 / 0.859). With the
   signal in the pixels and the probes working, the trained encoder’s
   scores have one remaining cause: the training erased the signal
   while chasing the unregularized prediction loss.
4. The scale collapsed and the shape partly survived: all 128 feature
   dimensions have std below 1e-3 (RankMe 45.6 of 128, against the random
   encoder’s 24.6 with no dead dimensions). The cloud shrank by three to
   four orders of magnitude without collapsing to a point.
5. RankMe and the probes order the two encoders in opposite directions
   (higher rank, worse probe). Effective rank measures the spread of the
   cloud; whether the labels live in that spread is what the probes
   answer. The diagnosis needs both numbers.
6. Instrument check. The linear scores in the tables come from the SGD
   grid, and a mis-tuned grid would produce a falsely bad score. A
   closed-form ridge fit of the same readout cross-checks them (MSE,
   lower is better). Trained encoder: ridge 0.668, probe 0.661. The
   two methods agree, so 0.66 reflects the features, and the fitting
   method is not the bottleneck. Random encoder: ridge 0.288, probe
   0.306. The exact fit finds a better linear readout on these random
   features than the grid did, 65% of the label variance explained
   (1 - 0.288 / 0.815) against the 62% in the random row of the window
   table (1 - 0.306 / 0.815); the trained encoder’s own scores do not
   move [eval].

## Compute accounting (report checklist item 4)

- GPU-hours: real run 09:38:48 + smoke 00:20:00 + failed import-smokes
  (55652, 55709) 26 s -> ~10.0 GPU-h of the 300 h/student quota [sacct].
- Peak VRAM: 12,605 MiB allocated (epoch 0), 12,607 MiB thereafter;
  13,728 MiB reserved, stable across all 30 epochs [log; instrumented by
  commit 4f4047e].
- Peak host RAM: MaxRSS 12,116,024 K (~11.6 GiB) for the run,
  11,623,764 K (~11.1 GiB) for the smoke, of 64 GB requested [sacct].
- Mixed precision: none; FP32 throughout [code].

## Artifacts

`/scratch/bn2426/fall26/checkpoints/active_matter-4frames-cnn-jepa-no-anti-collapse/`
[ls, du]:

- `ConvEncoder_{1,3,...,29}.pth`: 15 snapshots x 8.0 MB (8.0 MB matches
  2,056,304 params x 4 bytes: the size cross-check passes).
- `ConvPredictor_{1,3,...,29}.pth`: 15 snapshots x 3.1 MB.
- `last.pt`: 33 MB resume checkpoint (both components + optimizer + LR
  scheduler; atomic `os.replace` write).
- Total 198 MB. Save cadence ~39 min per snapshot = 2 epochs x 19.3 min,
  consistent with the 09:38:48 wall clock.
- Frozen-encoder evaluation artifacts (2026-12-05):
  /scratch/bn2426/fall26/eval/noanti-e29/ and .../noanti-random/ hold the
  features (train.npz, val.npz), meta.json, and results.json with the full
  probe grids, per-split floors, and per-target / per-trajectory scores [ls].
- Known quirk: no `config.yaml` is written into the run dir; the trainer
  only saves it when the dir does not yet exist (train.py:221-223), but the
  epoch-0 `last.pt` write creates the dir first (train.py:229). The fully
  resolved config lives verbatim at the top of the run log [code, ls].
- W&B offline runs: `offline-run-20261203_221219-0uus1thr` (this run) and
  `offline-run-20261203_205741-oncinmcy` (smoke); their dir-name timestamps
  are EST, the cluster logs UTC [ls].

## Notes and caveats

- **Counting convention**: the brief’s 8,750 / 1,200 / 1,300 count 16-frame
  windows, 81 - 2 x 16 + 1 = 50 per trajectory; this pipeline uses
  4-frame windows, 81 - 2 x 4 + 1 = 74 per trajectory, over the same
  175 / 24 / 26 trajectories, giving 12,950 / 1,776 / 1,924 [log;
  code: eval_probe.py].
