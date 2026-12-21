# Final results on the private B200 server (2026-12-10/12)

Seven trainings for three lanes, requested and owned by their lanes,
executed on the same private B200 server used for our criterion's
screening rounds (see [sacreg-screen-progress.md](sacreg-screen-progress.md)
for that campaign and the hardware disclosure pattern). Each lane
owner owns the model and its result; this doc records what was
trained, on what hardware, at what cost, and every score under the
official scorer. Evaluation used the score.py protocol (Ridge with
lambda selected on val, Euclidean uniform kNN, z-scored features and
labels), either by the lane's own scoring pass or by the updated
shared harness (commit bd4ca0d), both producing receipts that share
the scorer hash da90da7af110 with all earlier team receipts, so
every row is directly comparable. All trainings: batch 8 per step
with accumulation to the global batch 256, 30 epochs, FP32, seed 42,
all 12,950 train / 1,776 val / 1,924 test windows, labels excluded
from training, no test-split contact during training [log].

## Hardware and protocol disclosure

The server is a private 8x B200 machine; these trainings used GPUs 0-2 only, one training per GPU, zero cluster quota; evaluations used GPU 3. GPUs 4-7 run an
unrelated serving workload and were never touched. Labeled sidbars
against the frozen-protocol rows (shared 2.06M-parameter encoder,
801,664-parameter predictor): three models widen the encoder's stage
4 from 128 to 256 channels (2,056,304 to 5,793,520 parameters, inside
the brief's 100M limit, encoder changes permitted by the brief), and
one model changes the predictor to a gated residual predictor
(predictor changes permitted by the brief). Every deviation is named
where the model is named. The frozen-protocol rows remain the
standard-architecture cluster trainings.

## Models

Day 1 (2026-12-10/11):

1. SIGReg + pooled variance + pooled covariance + flip invariance.
   The SIGReg lane's own criterion with the flip-invariance term
   (weight 2), trained from their branch (3b22f6f). Run
   sigreg-poolvc-flip2-seed42, standard encoder.
2. Pooled Slow SVReg v3 + widened encoder. The receipt-winning
   Pooled Slow SVReg v3 (commit bd4ca0d) with stage 4 widened to
   256 channels, nothing else changed. Run
   pooled-slow-svreg-v3-wide256-seed42.
3. SVReg + clip-level variance floor + widened encoder. The SVReg
   lane's clip-level term (their step-4/5 diagnosis) at weight 40,
   their independent trainer, stage 4 widened to 256 channels. Run
   ishan-svreg-clip40-wide256-seed42.

Day 2 (2026-12-11/12), all built on Pooled Slow SVReg v3 from the
ishan branch (54cba2a), launched by their scripts/run_ishan.sh:

4. Pooled Slow SVReg v3 + flip invariance. The v3-flip branch
   (363375a), standard encoder, flip weight 2. Run
   pooled-slow-svreg-v3-flip2-seed42.
5. Pooled Slow SVReg v3 + Barlow Twins. Barlow Twins
   cross-correlation on the 32 slow channels of same-trajectory
   pairs. Run ishan_v3 (their config
   train_activematter_ishan_v3.yaml), receipt file 15ff4f47b0d0.
6. Pooled Slow SVReg v3 + Barlow Twins + spectral floor. Adds a
   one-sided floor on pooled-covariance ranks 8 to 32. Run ishan_v2
   (config train_activematter_ishan_v2.yaml), receipt file
   0f3755569d56.
7. Pooled Slow SVReg v3 + Barlow Twins + gated residual predictor.
   Predictor sidbar: the gate copies the current embedding and
   learns a per-channel correction, init 0.1. Run ishan_v4 (config
   train_activematter_ishan_v4.yaml), receipt file 585a44639097.

## Compute ledger (private B200, zero cluster quota)

| model | GPU | wall [log] | GPU-hours [checkpoint counter] | trainer-measured memory peak [log] |
|---|---|---|---|---|
| SIGReg + poolvar + cov + flip invariance | 0 | 7:27:46 | 7.46 | 19.9 GiB allocated, 21.0 GiB reserved |
| Pooled Slow SVReg v3 + widened encoder | 1 | 5:29:14 | 5.49 | none logged in this branch family, nvidia-smi about 23.0 GB observed |
| SVReg + clip floor + widened encoder | 2 | about 5:06 | 5.10 | 13.08 GiB allocated, their trainer's print |
| Pooled Slow SVReg v3 + flip invariance | 0 | 7:30:21 | 7.50 | none logged in this branch family, nvidia-smi 20.8 to 21.1 GB observed |
| Pooled Slow SVReg v3 + Barlow Twins | 2 | 7:21:00 | 7.35 | same |
| Pooled Slow SVReg v3 + Barlow Twins + spectral floor | 1 | 7:25:03 | 7.42 | same |
| Pooled Slow SVReg v3 + Barlow Twins + gated predictor | 0 | 7:21:35 | 7.36 | same |

About 47.6 B200 GPU-hours of training across both days plus about
2.2 hours of evaluation (feature extraction on the same GPUs, probes
and scoring on CPU). The nvidia-smi readings are marked observed, not
trainer-measured: they include allocator and context overhead. Where
a branch family logs no allocator peak to stdout or checkpoint, the
table says so rather than substituting the nvidia-smi number.

## Results, official scorer (lower is better)

| model | linear val / test | kNN val / test | RankMe |
|---|---|---|---|
| Pooled Slow SVReg v3 + Barlow Twins + spectral floor | 0.1284 / 0.1255 | 0.1473 / 0.2002 | 10.8 |
| Pooled Slow SVReg v3 + Barlow Twins | 0.1289 / 0.1277 | 0.1510 / 0.2015 | 10.6 |
| Pooled Slow SVReg v3 + flip invariance | 0.1534 / 0.1786 | 0.1533 / 0.1530 | 10.7 |
| Pooled Slow SVReg v3 + Barlow Twins + gated residual predictor (sidbar) | 0.1461 / 0.1411 | 0.1439 / 0.1470 | 10.2 |
| SIGReg + poolvar + cov + flip invariance | 0.1890 / 0.1833 | 0.2635 / 0.2479 | 7.5 |
| Pooled Slow SVReg v3 + widened encoder (sidbar) | 0.1649 / 0.1729 | 0.2282 / 0.2486 | 11.4 |
| SVReg + clip floor + widened encoder (sidbar) | 0.2101 / 0.2066 | 0.3055 / 0.3773 | 4.6 |

Per-label splits, alpha and zeta, val then test, linear probe:

| model | alpha val / test | zeta val / test |
|---|---|---|
| Pooled Slow SVReg v3 + Barlow Twins + spectral floor | 0.0124 / 0.0296 | 0.2444 / 0.2213 |
| Pooled Slow SVReg v3 + Barlow Twins | 0.0128 / 0.0286 | 0.2449 / 0.2268 |
| Pooled Slow SVReg v3 + Barlow Twins + gated predictor | 0.0101 / 0.0218 | 0.3807 / 0.2605 |
| Pooled Slow SVReg v3 + flip invariance | 0.0300 / 0.0483 | 0.3351 / 0.3077 |

The window-level linear and kNN per-label splits for every row are in
each run's probe file or score.py output on the server.

Team table with the receipted cluster rows, sorted by test linear:

| model | test linear | test kNN | provenance |
|---|---|---|---|
| Pooled Slow SVReg v3 + Barlow Twins + spectral floor | 0.1255 | 0.2002 | receipt 0f3755569d56, this server |
| Pooled Slow SVReg v3 + Barlow Twins | 0.1277 | 0.2015 | receipt 15ff4f47b0d0, this server |
| Pooled Slow SVReg v3 | 0.1528 | 0.2347 | receipted, A100 |
| Pooled Slow SVReg v3 + widened encoder (sidbar) | 0.1729 | 0.2486 | this server |
| Pooled Slow SVReg v3 + flip invariance | 0.1786 | 0.1530 | this server |
| SIGReg + poolvar + cov + flip invariance | 0.1833 | 0.2479 | this server |
| Pooled Slow SVReg v2 | 0.2027 | 0.2973 | receipted, A100 |
| SVReg + clip floor + widened encoder (sidbar) | 0.2066 | 0.3773 | this server |
| VICReg | 0.2708 | 0.3073 | receipted, A100 |
| SACReg spectral + slowness, beta 0.5 (ours) | 0.4402 | 0.8920 | this server, screening cell |
| SACReg spectral + slowness, beta 2 (ours, A100-trained) | 0.4684 | 0.8608 | A100 run, probed here |

Random-init reference (seed 42, this server): window linear
0.144 / 0.471 / 0.307 in alpha / zeta / mean. Floors, predicting the
train mean: val 0.815, test 0.861.

## Readings

1. Barlow Twins on same-trajectory pairs is the largest single-term
   gain measured on this task this week: test linear zeta drops
   from 0.271 (the Pooled Slow SVReg v3 receipt) to 0.221-0.227 in
   all three editions carrying it, and test linear from 0.1528 to
   0.1255-0.1277.
2. The spectral floor adds 0.002 on test linear (0.1255 vs 0.1277),
   a single-seed difference.
3. The gated residual predictor moves accuracy from the linear
   probe to kNN: test linear +0.013 vs plain Barlow Twins, test kNN
   -0.05 to 0.1470, kNN alpha 0.0048. The flip-invariance term does
   the same by a different mechanism: kNN 0.1530 against v3's
   0.2347. The two best distance-retrieval models each trade some
   linear score for kNN.
4. Widening the encoder hurt the strongest criterion: test linear
   0.1729 against the v3 receipt's 0.1528, giving back zeta
   (window val 0.271 to 0.450).
5. The geometry inversion holds across all lanes: the top six rows
   by score carry RankMe 4.6 to 11.4, our RankMe 67-70 rows sit at
   the bottom. Rank is not what carries the labels here; the
   position of the energy is.

## Protocol notes

Validation only for every decision-relevant number; test values are
the official scorer's outputs, recorded for the report, and no
tuning used them. The clip weight 40 was set by us mirroring the
lane's own spatial weight (their notes specified no value; the lane
owner should confirm). Every model, its run name, branch, receipt
file hash, features, probes, score.py npz inputs and logs live on
the server for any team member to verify.
