# Baseline retrains with the final model's v6 encoder (A100)

Purpose: brief section 4 fairness. The final model changes the encoder
relative to the shared one (three additions: a 12th input channel carrying
the orientation tensor's eigenvalue gap, computed on the clean windows
before noise augmentation; a 1x1 conv fusing average-pooled fine-stage
features into the final stage; and fusing the two remaining time slices at
stage 3). Per the brief, every baseline retrained with that same encoder on
the NYU HPC A100 partition before the comparison counts. The VICReg and
no-anti-collapse retrains differ from their original baselines only in the
encoder and the run name. The SIGReg retrain also differs in its weight: it
uses bcs 1, from an earlier config whose run was cancelled (job 57013),
while the original SIGReg baseline that was scored uses bcs 20 (job 58470,
test 0.2693 linear / 0.5223 kNN, receipt 4cf6ed1fbacf). The two SIGReg
scores therefore do not isolate the effect of the encoder.

Terms: all scores are MSE from the course scorer `score.py` (hash
da90da7af110) on z-scored labels, lower is better. "linear" is ridge
regression on the frozen encoder's mean-pooled 128-dimensional embeddings,
"kNN" is uniform Euclidean kNN with k=10 or k=20, both selected by the
scorer on the validation split. "alpha" and "zeta" are the two target
parameters; the mean columns average the two per-label scores. No run in
this table ever saw a label during training (`include_labels: false`);
evaluation reads only the frozen final checkpoint (highest epoch,
ConvEncoder_29.pth).

## Models (named by content)

- **Ours, without flip**: Pooled Slow SVReg v3 + Barlow Twins + spectral
  floor with the v6 encoder (run ishan_v6, Slurm job 83496). This is the
  model compared with the baselines below. It is not the leaderboard entry,
  which was an earlier model on the original encoder (receipt 0f3755569d56).
  All runs in this document came after the presentation deadline, as
  discussed with the course TA.
- **Final model**: the same model plus flip invariance (run
  exp_i_v6_flip05, test 0.0516 linear / 0.0543 kNN, receipt 74e630cf22e7).
  See the main README; it is not part of the comparisons below.
- **VICReg baseline**: prediction MSE plus variance and covariance
  penalties (sim 2 / std 40 / cov 2), retrained with the v6 encoder.
- **No-anti-collapse control**: prediction MSE only (sim 2 / std 0 / cov 0),
  retrained with the v6 encoder.
- **SIGReg baseline**: prediction MSE plus the Epps-Pulley Gaussian test on
  random projections (sim 2 / bcs 1; the variance and covariance
  coefficients are unused on this loss path), retrained with the v6 encoder.
  See the implementation note below.

### SIGReg implementation

This arm adapts the provided loss; it does not run it unchanged. Compared
with the official [LeJEPA](https://arxiv.org/abs/2511.08544)
[code](https://github.com/rbalestr-lab/lejepa):

| | LeJEPA | Provided code | This baseline |
|---|---|---|---|
| Random directions | new every step | same every step | new every step |
| One sample is | one embedding vector per image | one flattened feature map per clip (8 per batch) | one spatial token |
| Statistic multiplied by sample count N | yes | no | no |

Without the factor N, the weight of 1 is not directly comparable with
LeJEPA's. We did not test bcs 20, or a pooled version, with this encoder,
so this result may understate SIGReg.

## Test results

| Model | test linear alpha | test linear zeta | test linear mean | test kNN mean | Receipt file hash |
|---|---|---|---|---|---|
| Ours, without flip (v6 encoder + team criterion) | 0.0270 | 0.1092 | **0.0681** | **0.0719** | 7abc81f94db4 |
| No-anti-collapse control (v6 encoder) | 0.2396 | 0.2428 | 0.2412 | 0.2787 | b01c463eb113 |
| SIGReg baseline (v6 encoder) | 0.2755 | 0.3276 | 0.3016 | 0.4511 | 22ba26361014 |
| VICReg baseline (v6 encoder) | 0.2530 | 0.5910 | 0.4220 | 0.3877 | a98700149fc8 |

Comparisons, with arithmetic: our 0.0681 linear (without flip) is 3.54x
lower than the best retrained baseline (no-anti-collapse: 0.2412 / 0.0681),
and 4.43x and 6.20x lower than SIGReg (0.3016 / 0.0681) and VICReg
(0.4220 / 0.0681). On kNN: 3.88x, 6.27x and 5.39x respectively (0.2787 /
0.0719, 0.4511 / 0.0719, 0.3877 / 0.0719). With the encoder held fixed,
the training criterion is the differentiator.

The v6 encoder alone does not explain our model's score. The same
VICReg loss trained on the previous shared encoder scored 0.2708 linear /
0.3073 kNN (Slurm job 55824, receipt file hash 118ebfd61b11); with the v6
encoder it scores 0.4220 / 0.3877, worse on both. The encoder's benefit is
criterion-dependent: what wins is the criterion + encoder combination, not
the encoder by itself.

Validation split, same ordering: ours without flip 0.0703 linear / 0.0832 kNN;
no-anti-collapse 0.2100 / 0.2463; SIGReg 0.2816 / 0.3586; VICReg 0.4290 /
0.3248.

## Same-encoder proof

The encoder built from the final model's config and from each retrain
config has the identical state-dict fingerprint: 2,040,432 parameters, 12
input channels in the stem, 211 state keys, md5 digest
454b4951ae24ad7cf29d66889a11e02c over all parameter names and shapes. For
contrast, the previous shared encoder (11-channel stem, 2,056,304
parameters) hashes to da1c9071c1e2f67720a3c80a14cdbb74. Every run's
meta.json independently records `n_encoder_params: 2040432`, and every
training log's printed resolved config shows the three encoder flags on.

## Protocol (identical across all four runs)

Config per arm below; shared values: 4 input frames, 30 epochs, batch size 8
accumulating to effective global batch 256, lr 1e-3 on a cosine schedule
with 0 warmup steps (the configs request 2 epochs, but the code skips
warmup for this dataset), weight decay 0.05, Gaussian input noise std 1.0 during
training only, seed 42, the full training split (12,950 windows over 175
trajectories; validation 1,776 / 24, test 1,924 / 26), no warm start, no
labels. Evaluation: frozen encoder, fixed mean pooling, official
`score.py`; the scorer selects lambda and k on validation before touching
test.

## Devices, time and memory

All runs: 1x NVIDIA A100-SXM4-40GB (40,960 MiB), NYU HPC Slurm partition
c12m85-a100-1, account ds_ga_1008_002-2026fa, torch 2.14.1+cu126 inside
the cuda12.6.2 singularity image. The three retrains ran in parallel
(2026-12-19, started 05:06-05:15, ended by 15:50).

| Run | Slurm job | Training wall time (final epoch bar) | Elapsed incl. eval (slurm) | Peak memory (trainer print) |
|---|---|---|---|---|
| VICReg baseline, v6 encoder | 84983 | 10:37:32 | 10:44:21 | 13.96 GiB |
| No-anti-collapse control, v6 encoder | 84984 | 10:12:43 | 10:18:53 | 13.96 GiB |
| SIGReg baseline, v6 encoder | 85006 | 9:57:41 | 10:03:46 | 14.42 GiB allocated, 15.26 GiB reserved |

Total: 31.1 A100-hours for the three retrains (10.624 + 10.210 + 10.03
gpu-hours per the trainers' own accounting), delivered in about 10.7 hours
of wall time. Our model without flip trained under the same partition and
protocol (Slurm job 83496); its artifacts are in results/a100/ishan_v6_30ep/.

## Artifacts

One directory per arm under `results/a100/v6_baselines/`, original file
names kept so the receipt lines still match their files:
`test.txt` and `validation.txt` (scorer output verbatim, the receipt line at
the end), the scorer-input `<name>.npz` (sha-256 prefixes
a98700149fc8, b01c463eb113, 22ba26361014, equal to the receipt file
hashes), the extracted features for all three splits (`train.npz`,
`val.npz`, `test.npz`), `results.json` (the probe grid), `meta.json`
(records the evaluated checkpoint ConvEncoder_29.pth, parameter count,
seed, pooling, window and trajectory counts), and `train.out` (the full
job stdout: resolved config, training bars, memory prints, eval log).
`slurm_ledger.txt` holds the three jobs' states, elapsed times and start
and end stamps.

## Receipts (verbatim)

```
MSE on test
file                      F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
/scratch/bn2426/fall26/exp/vicreg_v6/eval/vicreg_v6.npz  4    0.2530    0.5910  0.4220      1  0.3312  0.4442  0.3877  20

receipt vicreg_v6.npz  file a98700149fc8  score.py da90da7af110  F 4  d 128  linear 0.4220  kNN 0.3877
```

```
MSE on test
file                      F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
/scratch/bn2426/fall26/exp/noanti_v6/eval/noanti_v6.npz  4    0.2396    0.2428  0.2412      1  0.3238  0.2337  0.2787  20

receipt noanti_v6.npz  file b01c463eb113  score.py da90da7af110  F 4  d 128  linear 0.2412  kNN 0.2787
```

```
MSE on test
file                      F  linear α  linear ζ  linear      λ   kNN α   kNN ζ     kNN   k
/scratch/bn2426/fall26/sigreg_v6/eval/sigreg_v6.npz  4    0.2755    0.3276  0.3016     10  0.4199  0.4822  0.4511  20

receipt sigreg_v6.npz  file 22ba26361014  score.py da90da7af110  F 4  d 128  linear 0.3016  kNN 0.4511
```
