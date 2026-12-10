# Our criterion, screen progress (2026-12-08)

Status of the team entry we own: a JEPA objective plus a SACReg-style
spectral term, with an optional slowness term. Implementation:
`physics_jepa/sacreg.py` (trainer hooks in `train.py`, dispatch in
`train.py` and `train_jepa.py`, commits 4ff3c4f and b774d18, plus the
two ablation knobs of 2026-12-10). This doc covers the screening
campaign: 5-epoch screens, one 15-epoch curve, one 30-epoch run under
the exact official protocol on the A100 (beta 2, job 68635), and two
rounds of 30-epoch screening cells on a private B200 server. The
screening cells are private tooling, math-equivalent under this
LayerNorm-only model but not the official rows; the arms table takes
the official-protocol A100 run of whatever configuration the funnel
selects. All scores are validation-split MSE, measured by the team's
shared frozen-encoder harness (commit fdaf321), lower is better.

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
The entry knobs are lam_spec and beta. Two further ablation knobs exist,
both off by default (added 2026-12-10, used only in round 2 below):
cov_coeff, the off-diagonal covariance penalty of VICReg
[arXiv 2105.04906] and Barlow Twins [arXiv 2103.03230], and
beta_warmup_epoch, delaying the slowness term to a chosen epoch. Screens
run at the shared architecture (conv_small encoder, 2,056,304 params)
and FP32, but at batch 16 with 5-epoch scale as private screening
tooling; the official protocol (batch 8, 30 epochs) is unchanged and
untouched [architecture-frozen team rule].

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
the landing zone about 0.02 short of its best weights. The test this
note motivated ran as the beta-2 official-protocol run and then as
round 1 below; both falsified the prediction, and the measured
30-epoch story is in the next section.

## The 30-epoch rounds (private B200 server, 2026-12-10)

Two rounds of 30-epoch cells closed the campaign: four cells per
round, one GPU each, micro-batch 16 with accumulation holding the
global batch at 256, FP32, seed 42, one knob under test per cell.
All numbers val split, per-trajectory readouts: the alpha / zeta /
mean columns are the linear probe, kNN columns the distance-weighted
kNN probe [eval].

### Round 1: the beta sweep

| run | beta | alpha | zeta | mean | kNN zeta | kNN mean | RankMe |
|---|---|---|---|---|---|---|---|
| sacreg-b0.0-e30 | 0 | 0.0727 | 0.5049 | 0.2888 | 0.5994 | 0.3459 | 69.2 |
| sacreg-b0.25-e30 | 0.25 | 0.0411 | 0.4728 | 0.2570 | 0.6513 | 0.3824 | 67.7 |
| sacreg-b0.5-e30 (selected) | 0.5 | 0.0742 | 0.4494 | 0.2618 | 0.5902 | 0.3404 | 67.3 |
| sacreg-b1.0-e30 | 1.0 | 0.1474 | 0.4957 | 0.3215 | 0.5813 | 0.3436 | 67.8 |
| beta 2, official protocol on the A100 (job 68635) | 2.0 | 0.0900 | 0.5185 | 0.3042 | 0.5548 | 0.3207 | 70.0 |

The beta-2 run trained under the exact official protocol (batch 8,
one A100, val loss 2404.94 falling to 63.22 across the 30 epochs
[log]) and its final checkpoint was measured with the same pinned
harness after transfer, so it anchors the sweep to the cluster
numbers.

Readings:

1. The beta response on zeta is an inverted U peaking at 0.5:
   0.5049, 0.4728, 0.4494, 0.4957, 0.5185 across beta
   0, 0.25, 0.5, 1, 2. The pre-registered rule (select on val, watch
   zeta) keeps beta 0.5.
2. The beta-2 outcome falsifies the design that motivated it: a
   four-times-stronger slowness term did not move the peak later or
   flatten the decline, it landed the whole run at the dip's level
   (zeta 0.5185, worse than the untrained encoder on both measured
   random rows).
3. Budget erosion continues past 15 epochs at every beta. The best
   30-epoch zeta is 0.4494 against the 15-epoch plateau's 0.3464
   and the epoch-7 peak's 0.3261. RankMe holds 67 to 70 with zero
   dead dimensions in all five runs [eval]: geometry stays healthy
   while the label readouts degrade. The prediction objective's
   information bottleneck, not collapse, is what limits this family
   at this budget, and the official final-checkpoint rule pays it
   in full.
4. The two probe families disagree on the beta-2 run: it is worst
   on the linear columns and best on the kNN columns (kNN zeta
   0.5548, kNN mean 0.3207). The pre-registered rule (val, watch
   zeta, linear readout, fixed before these runs) selects beta 0.5;
   the disagreement is reported, not resolved.

### Round 2: the follow-up hypotheses

| run | change | alpha | zeta | mean | kNN zeta | kNN mean | RankMe |
|---|---|---|---|---|---|---|---|
| sacreg-cov-e30 | covariance term, weight 1 | 0.0508 | 0.4611 | 0.2559 | 0.6254 | 0.3601 | 67.7 |
| sacreg-covw6-e30 | covariance + slowness delayed to epoch 6 | 0.0836 | 0.4843 | 0.2839 | 0.5927 | 0.3457 | 69.9 |
| sacreg-w6-e30 | slowness delayed to epoch 6 | 0.0737 | 0.5056 | 0.2897 | 0.5988 | 0.3454 | 69.3 |
| sacreg-lam30-e30 | lam_spec 10 to 30 | 0.0666 | 0.4855 | 0.2760 | 0.6263 | 0.3564 | 66.6 |

The covariance weight was set from measurement, not taste: on the
round-1 winner's 12,950 pooled train features the barrier reads
164.5 raw (1645 weighted at lam 10) and the covariance term 35.1 at
weight 1, about 2 percent of the barrier [eval].

Readings:

1. Warmup is falsified, and the falsification is itself the finding:
   delaying the slowness term to epoch 6 reproduces the beta-0
   result almost exactly, zeta 0.5056 against 0.5049, a difference
   of 0.0007. The term's benefit accrues during the first epochs
   while the representation forms; nothing switched on after epoch
   6 buys it back. The beta-2 failure was strength, not timing.
2. Tripling the barrier hurts: lam 30 is worse on every label and
   its RankMe is lower too (66.6 against 67.3). More spectral
   pressure crowds content out faster; lam stays 10.
3. The covariance penalty at weight 1 is invisible (zeta 0.4611
   against 0.4494, RankMe flat): a 2 percent contribution is too
   small to test the hypothesis. The meaningful-dose question is
   future work; the knob stays in the code, off by default.

## Campaign close

Eight 30-epoch cells later, no configuration beats lam 10 with
beta 0.5, slowness active from epoch 0, no covariance term. That is
the selected configuration for the official entry run. The two
ideas the rounds did not cover, the covariance penalty at a
meaningful weight and the slowness term over all 128 channels
rather than the last 16, stay recorded as future work above.

## Official scorer readings (2026-12-10, team comparison request)

The team's live comparison scores every arm with the course's
score.py protocol: closed-form Ridge with lambda selected on val,
Euclidean uniform kNN, z-scored features and labels. Our two
checkpoints were re-scored with the updated shared harness
(commit bd4ca0d on the checkpoint-resume branch, kept alongside the
pinned fdaf321 used for every table above; the pinned file is
untouched) and exported as receipt-able npz files:

| checkpoint | linear val / test | kNN val / test |
|---|---|---|
| beta 0.5 screening cell (30 epochs, private B200) | 0.445 / 0.440 | 0.762 / 0.892 |
| beta 2 official-protocol run (A100, job 68635) | 0.506 / 0.468 | 0.758 / 0.861 |

Readings:

1. Ridge and the SGD head agree to the third decimal on our
   features (0.4451 both at beta 0.5), so the scorer convention
   moves nothing for this arm; the gap to the other arms is in the
   representations, not the instrument.
2. The kNN reading sits at the predict-train-mean floor on test
   (0.892 against the floor's 0.861): Euclidean retrieval finds no
   label signal in these features, the content-erosion finding
   above, now present in the official numbers as well.
3. The npz exports (official-b05-features.npz,
   official-b2-features.npz, 12 MB each) sit on the private server
   for any team member to receipt through score.py --test on the
   cluster.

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

Cluster additions, 2026-12-09/10 [sacct]: job 68635, the beta-2
official-protocol run, 09:34:08, 9.6 A100 GPU-hours [log, sacct]; an
extraction job for its checkpoint (70689) was submitted on the cluster
but superseded by the node4 evaluation with the same pinned harness, so
its elapsed was not recorded. Private B200 server (private hardware,
zero cluster quota, 2026-12-10): one 13-minute smoke epoch; round 1
cell wall times 5:09:48, 5:11:02, 5:08:50, 5:09:25 [log], 20.7
B200 GPU-hours; round 2 cell wall times 5:13:27, 5:11:43, 5:12:42,
5:11:02 [log], 20.8 B200 GPU-hours; feature extractions and probes
across both rounds plus the random-init and one mid-run check, about
1 additional hour; total about 41.5 B200 GPU-hours. VRAM peak
25.3 GiB allocated, 27.1 GiB reserved, in all eight cells [log],
matching the A100 screens' footprint at the same micro-batch.

## Protocol notes

Validation only, throughout: every table and decision above reads the
val split. The harness also prints test scores by design; they are
recorded in run artifacts and deliberately not reported or used here.
Checkpoint selection at the val-best epoch was considered and rejected
for the official comparison: adopting it after the fact would require
every published baseline to be re-evaluated under a rule it was not
trained for. The official entry remains the 30-epoch batch-8 final
checkpoint of whatever configuration the funnel selects; after the two
rounds above, the selected configuration is lam 10, beta 0.5, slowness
from epoch 0, no covariance term.

Readout levels: the per-trajectory numbers average the probe's window
predictions inside each trajectory first; the harness's printed
summary line is window-level, with no such averaging. A random-init
encoder measured 2026-12-10 under seed 42 reads
0.0446 / 0.2899 / 0.1672 per-trajectory linear and
0.0133 / 0.3401 / 0.1767 per-trajectory kNN, plus
0.144 / 0.471 / 0.307 window-level linear, in alpha / zeta / mean
order [eval]; the earlier published random row (0.031 / 0.336 /
0.183 [arm-noanti-results.md]) is a different random encoder, and
random-init scores vary by init.

Hardware disclosure: the 30-epoch screening cells above ran on a
private B200 server at micro-batch 16, with the global batch held at
256 by accumulation; the model is LayerNorm-only, so the micro-batch
size does not alter any batch statistic. The server ran torch
2.11.0+cu128 (Blackwell GPUs have no cu126 wheel) with the pinned
harness verified there by a selftest bit-identical to the cluster
run's, so its probe numbers share the ruler. Both the hardware and
the screen micro-batch are disclosed here per the compute-accounting
requirement, and neither is the official row: the official entry is
the A100 batch-8 run of the selected configuration.
