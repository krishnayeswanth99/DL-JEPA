# Results: no-anti-collapse control arm

Step-1 diagnosis arm (the "none" column of the comparison table). Config
`configs/train_activematter_noanti.yaml` equals the official
`train_activematter_fall26.yaml` with the anti-collapse coefficients zeroed
(`std_coeff: 0`, `cov_coeff: 0`); everything else identical [code: config
diff]. The loss is the brief's eq. (1) with lambda = 0: `2 x MSE` between
predicted and target embeddings [code: model.py:145-149].

## Run identity

- Cluster job 55941, state COMPLETED; 1 x A100 40GB, partition c12m85-a100-1,
  account ds_ga_1008_002-2026fa; node b-19-92 [sacct].
- Zero preemptions: `restart 0` in the log, no `resumed` lines [log 55941].
- Start 2026-12-04T03:11:41, end 2026-12-04T12:50:29, elapsed 09:38:48;
  the cluster clock is UTC (verified with `date` on the node) [sacct, log].
- Seed 42 (random / numpy / torch; dataloader workers derive from
  torch.initial_seed) [log].
- Precision: FP32, no mixed precision — deliberate, all four arms share
  precision so the criterion stays the only variable [code].
- Model: ConvEncoder 2,056,304 params + ConvPredictor 801,664 params
  [log] — well under the brief's 100M limit.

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

## Diagnosis: the collapse signature

A 7-order-of-magnitude decay of the prediction loss over 30 epochs. With
lambda = 0, nothing penalizes a shrinking representation: the encoder's
cheapest route to low prediction error is to map all inputs toward a small
region so that the predictor's job becomes trivial — the trivial solution
the brief's section 1 warns about. Near-zero loss is a symptom, not a win.

Supporting evidence:

- **Determinism at init**: first-batch loss `0.728015124797821` is
  bit-identical across the 1-epoch smoke (job 55718, node b-10-193) and this
  run (node b-19-92) — seed, weight init, and data order replay exactly
  [log 55718, 55941].
- **Train/val agreement at every epoch**: each epoch's first training batch
  loss tracks the previous epoch's validation loss to ~3 significant figures
  (epoch 1 opens at 4.32e-4, epoch 0's val closed at 4.31e-4; the same holds
  through epoch 29). The trivial solution is a property of the objective, not
  split memorization [log 55941].
- **Within-epoch divergence on different hardware**: epoch-0 val loss differs
  between the smoke (4.80e-4) and this run (4.31e-4) despite the identical
  seed — cudnn benchmark-mode kernels accumulate differently across nodes.
  Determinism holds for init and data order, not for bitwise training
  dynamics [log, sacct].
- **Curve shape**: smooth decay to a float32-floor (~2.6e-8) with
  non-monotonic early bumps (epoch-3 spike 9.19e-4) consistent with noise
  augmentation jostling a near-degenerate solution — a plateau at a
  physics-limited error is conspicuously absent [log, inferred].

Embedding-level collapse metrics (feature std, pairwise cosine, RankMe per
Garrido et al. 2022) are planned on the frozen checkpoint series; the
protocol will be frozen-encoder, noise-free inputs.

## Compute accounting (report checklist item 4)

- GPU-hours: real run 09:38:48 + smoke 00:20:00 + failed import-smokes
  (55652, 55709) 26 s -> ~10.0 GPU-h of the 300 h/student quota [sacct].
- Peak VRAM: 12,605 MiB allocated (epoch 0), 12,607 MiB thereafter;
  13,728 MiB reserved — stable across all 30 epochs [log; instrumented by
  commit 4f4047e].
- Peak host RAM: MaxRSS 12,116,024 K (~11.6 GiB) for the run,
  11,623,764 K (~11.1 GiB) for the smoke, of 64 GB requested [sacct].
- Mixed precision: none; FP32 throughout [code].

## Artifacts

`/scratch/bn2426/fall26/checkpoints/active_matter-4frames-cnn-jepa-no-anti-collapse/`
[ls, du]:

- `ConvEncoder_{1,3,...,29}.pth` — 15 snapshots x 8.0 MB (8.0 MB matches
  2,056,304 params x 4 bytes: the size cross-check passes).
- `ConvPredictor_{1,3,...,29}.pth` — 15 snapshots x 3.1 MB.
- `last.pt` — 33 MB resume checkpoint (both components + optimizer + LR
  scheduler; atomic `os.replace` write).
- Total 198 MB. Save cadence ~39 min per snapshot = 2 epochs x 19.3 min,
  consistent with the 09:38:48 wall clock.
- Known quirk: no `config.yaml` is written into the run dir — the trainer
  only saves it when the dir does not yet exist (train.py:221-223), but the
  epoch-0 `last.pt` write creates the dir first (train.py:229). The fully
  resolved config lives verbatim at the top of the run log [code, ls].
- W&B offline runs: `offline-run-20261203_221219-0uus1thr` (this run) and
  `offline-run-20261203_205741-oncinmcy` (smoke). Their dir-name timestamps
  are EST (UTC-5) while sacct's are UTC — cross-check: 22:12:19 EST =
  03:12:19 UTC ~= sacct start 03:11:41 [ls, sacct].

## Notes and caveats

- **Counting convention**: the brief reports 8,750 training samples; the
  loader counts 12,950 context/target block pairs [log]. The units differ
  (block pairs vs trajectory samples); the report must state its counting
  convention so numbers reconcile [inferred].
- **Probe expectation**: with z-scored targets, predicting the dataset mean
  scores MSE = 1.0. If the collapse reading is right, this arm's frozen-
  encoder linear and kNN probes should land at or near that floor [brief,
  inferred]. This is the falsifiable prediction the upcoming eval script
  will test.
