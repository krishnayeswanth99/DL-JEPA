# Our criterion, screen progress (2026-12-08)

Status of the team entry we own: a JEPA objective plus a SACReg-style
spectral term, with an optional slowness term. Implementation:
`physics_jepa/sacreg.py` (trainer hooks in `train.py`, dispatch in
`train.py` and `train_jepa.py`, commits 4ff3c4f and b774d18). This doc
covers only screening runs and one 15-epoch run of the same screen
protocol. No 30-epoch official run of this criterion has been made yet,
so no number below is comparable to the official arms table. All scores
are validation-split MSE, measured by the team's shared frozen-encoder
harness (commit fdaf321), lower is better.

## Objective

    loss = sim_coeff * MSE(pred, target embedding)
         + lam_spec * SACReg(pooled embedding rows)
         + beta * slowness(last 16 pooled channels)

SACReg is the spectral anti-collapse term of lambda-JEPA
[arXiv 2609.35288]: a log-determinant barrier that explodes if any
latent direction loses variance, plus a mean term against drift and a
trace term capping total scale. The slowness term is the public form of
Ren et al. [arXiv 2611.35007, Eq. 2], a variance-normalized
slow-feature penalty on the last 16 channels; it protects factors
constant along a trajectory, which is what both of our labels are.
The two knobs are lam_spec and beta. Screens run at the shared
architecture (conv_small encoder, 2,056,304 params) and FP32, but at
batch 16 with 5-epoch scale as private screening tooling; the official
protocol (batch 8, 30 epochs) is unchanged and untouched
[architecture-frozen team rule].

## Screen protocol

5 epochs, micro-batch 16 (accumulation holds the global batch at 256,
809 micro-batches per device), FP32, seed 42, one A100 40GB per run.
Micro-batch is 16 because 32 does not fit: the first cell was
submitted at 32 and died on the first forward needing about 40.4 GB
against the card's 39.5 [log, job 62036]; 16 peaked at 25.3 GB
allocated and 27.0 GB reserved in every run [log]. The model is
LayerNorm-only, so the micro-batch change does not alter any batch
statistic; the optimizer sees the same 253 updates.

## Evaluation instrument

The shared ruler: frozen encoder weights, mean-pooled 128-dim features
per window, labels are the two trajectory-constant simulation
parameters of the brief, alpha (active dipole strength) and zeta
(steric alignment), z-scored with train-split statistics only. The
encoders never trained on labels and never saw one; probes are the
only place labels enter, fit on train, hyperparameters chosen on val.
The floor is the MSE of predicting the train-split mean, which equals
the label variance: 0.772 for alpha, 0.859 for zeta, 0.815 averaged on
val. A "per-trajectory" score first averages the window predictions
inside each trajectory, which cancels window noise; labels are
constant within a trajectory, so this is denoising, not extra
information. Variance explained below is 1 - MSE / floor [eval].

## Screen grid (5-epoch runs, all numbers val, per-trajectory linear readout)

| Run | lam_spec | beta | alpha | zeta | mean |
|---|---|---|---|---|---|
| random init (untrained, 0 epochs) | - | - | 0.031 | 0.336 | 0.183 |
| noanti arm (no regularizer, 30 epochs) | - | - | 0.286 | 0.848 | 0.567 |
| SACReg lam 10, no slowness (job 62429) | 10 | 0 | 0.0421 | 0.5367 | 0.2894 |
| SACReg lam 10, slowness 0.5 (job 62485) | 10 | 0.5 | 0.0477 | 0.5074 | 0.2775 |
| SACReg lam 1, no slowness (job 64689) | 1 | 0 | 0.0397 | 0.5399 | 0.2898 |
| SACReg lam 1, slowness 0.5 (job 65364) | 1 | 0.5 | not run; nodes failed before it executed [sacct] | | |

Random-init and noanti rows are the previously published baseline
numbers at matching readouts [arm-noanti-results.md].

Readings:

1. Collapse is cured at any lambda. Every SACReg run ends with
   RankMe at 78.8 to 82.8 of 128 and zero dimensions below 1e-3 std,
   against the noanti arm's 45.6 with all 128 dead [eval]. The barrier
   does its one job at both weights.
2. Lambda is flat between the bookends. Lam 10 with no slowness and
   lam 1 with no slowness differ by under 2% on every readout (zeta
   0.5367 vs 0.5399), so the barrier's weight is not what limits the
   current scores.
3. Slowness moves the hard target. At lam 10, adding slowness 0.5
   improves zeta by 0.029 (0.5367 - 0.5074) and costs 0.006 on alpha
   (0.0421 - 0.0477) [eval].
4. At five epochs every SACReg run trails the untrained random
   encoder on the mean readout; this motivated the curve measurement
   below rather than any knob change, since lam flatness already
   showed the knobs were not the limit at this budget.

## The 15-epoch curve (lam 10 with slowness 0.5, job 65615, COMPLETED 04:41:07)

Same configuration as the "SACReg lam 10, slowness 0.5" screen above,
15 epochs instead of 5, snapshots probed at saved epochs,
per-trajectory linear readout [eval]:

| epoch | alpha | zeta | mean | RankMe |
|---|---|---|---|---|
| 1 | 0.0394 | 0.4608 | 0.2501 | 56.4 |
| 5 | 0.0477 | 0.5074 | 0.2775* | 78.8 |
| 7 | 0.0420 | 0.3261 | 0.1841 | 65.4 |
| 9 | 0.0459 | 0.3412 | 0.1935 | 65.5 |
| 11 | 0.0529 | 0.3527 | 0.2028 | 66.2 |
| 13 | 0.0506 | 0.3489 | 0.1997 | 66.6 |
| 15 (final) | 0.0502 | 0.3464 | 0.1983 | 66.5 |

*epoch-5 row of this table is the independent "SACReg lam 10,
slowness 0.5" screen; the 15-epoch run's own epoch-5 snapshot was not
probed. RankMe rises and falls with nothing dead in any snapshot:
0 dimensions below 1e-3 std throughout.

The shape, not any single value, is the finding:

1. Dip. Quality worsens from epoch 1 to 5 while RankMe climbs
   56 to 79: the barrier's geometry change (scale inflation toward
   unit variance) dominates early training. Prediction MSE rose
   across the same epochs in every run (batch-0 train losses
   0.728 to 2.401 onward) [log]: the target scale moved and the
   predictor refit it.
2. Peak. At epoch 7, zeta reaches 0.3261:
   1 - 0.3261 / 0.859 = 62% of zeta variance explained, the best
   zeta reading of this criterion, and better than the untrained
   random encoder's 0.336 (0.336 - 0.3261 = 0.010). The mean reaches
   0.1841, 1 - 0.1841 / 0.815 = 77%, against random's 0.183. This is
   the first point where the criterion reaches the random baseline.
3. Decline. From epoch 7 on, both targets degrade about 0.01 per two
   epochs (zeta 0.3261 to 0.3412 to 0.3527) while RankMe is flat
   (65.4 to 66.2) and the run's own validation loss keeps improving:
   78.5 (epoch 4) to 67.4 (epoch 9) to 62.7 (epoch 13) [log,
   jepa-65615.out]. The final epoch broke the monotone run: 63.2,
   up 0.55 (0.9%) from epoch 13, the only increase in fifteen values
   [log]. Magnitude aside, at the last epoch the objective stops
   improving just as the label readouts are still degrading: past
   the peak, the two signals eventually move together, which is the
   ordinary overfit shape, on top of the bottleneck stretch before
   it. The decline then flattens into a plateau: zeta over epochs
   11, 13 and 15 reads 0.3527, 0.3489, 0.3464, three points within
   0.006 [eval]. The plateau, not the peak, is what a 30-epoch run
   inherits: about 0.02 above the epoch-7 best.
   Objective improving while spectrum is frozen and content
   fades, over epochs 7 to 13, identifies the mechanism: the
   prediction objective optimizes away trajectory-constant,
   prediction-irrelevant variance, which is what the labels are made
   of. The barrier protects dimensionality; it does not protect
   content.

Interpretation note: any single-budget probe would mislabel this
criterion. At five epochs it looks broken, at seven it beats random
zeta; at thirty, on a different lr schedule, the plateau reading puts
the landing zone about 0.02 short of its best weights. The
official-run plan waits on the next screen, which tests the one term
designed to resist the decline.

## Next experiment (designed, not run)

Beta 0.5 to 2.0 at 15 epochs, same everything else, run name
sacreg-slow-b2-r6. Prediction: if the decline is the information
bottleneck above, a four-times-stronger slowness term should move the
peak later and flatten the decline; its own snapshot curve is compared
against the table above, same lr schedule, same epochs, point for
point.

## Compute ledger

Trainings [sacct]: 62429 01:34:06, 62485 01:34:10, 64689 01:34:45,
65615 04:41:07; 1.568 + 1.569 + 1.579 + 4.685 = 9.4 GPU-hours
training. Feature extractions on A100 [sacct]: 63364 00:04:52,
63365 00:04:45, 65463 00:04:54, 65539 00:04:51; 19:42 total, about
0.33 GPU-hours. Snapshot extraction for the 15-epoch curve ran on the
CPU partition (job 67707, five sweeps, about 26 minutes each).
Losses paid to infrastructure, for
honesty and for anyone who hits the same wall: 62035 (5 s, two
containers raced one read-write overlay; fixed by per-job overlay
copies, commit b774d18), 62036 (1:24, the batch-32 OOM that set
batch 16), 64690 (10:03, node never mounted /scratch), 65364, 65596,
65603 (2 to 5 s each, same class), 62520 (32 s, hydra config
location; fixed by passing --config with the repo yaml). The 2-GPU
partition (c24m170-a100-2) was unusable this period: fleet-wide
failed node boots with "ResumeTimeout reached" [sinfo], all our
attempts there died in queue states without executing, so no GPU time
was billed there. VRAM peak 25.3 GiB allocated, 27.0 GiB reserved, in
all four trainings [log].

## Protocol notes

Validation only, throughout: every table and decision above reads the
val split. The harness also prints test scores by design; they are
recorded in run artifacts and deliberately not reported or used here.
Checkpoint selection at the val-best epoch was considered and rejected
for the official comparison: adopting it after the fact would require
every published baseline to be re-evaluated under a rule it was not
trained for. The official entry remains the 30-epoch batch-8 final
checkpoint of whatever configuration the funnel selects.
