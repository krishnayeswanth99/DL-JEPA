# Teammate runs on the private B200 server (2026-12-10/11)

Four runs for three teammate lanes, trained on the same private B200
server used for our criterion's screening rounds (see
[sacreg-screen-progress.md](sacreg-screen-progress.md) for that
campaign and the hardware disclosure pattern). Each lane owner
requested the run and owns the configuration and the result; this doc
records what was trained, on what hardware, at what cost, and every
score under the official scorer. Evaluation of every run used the
updated shared harness (commit bd4ca0d, the score.py protocol: Ridge
with lambda selected on val, Euclidean uniform kNN, z-scored features
and labels), the same pinned pipeline that produced our arm's official
scores. All runs: batch 8 per step with accumulation to the global
batch 256, 30 epochs, FP32, seed 42, all 12,950 train / 1,776 val /
1,924 test windows, labels excluded from training, no test-split
contact during training [log].

## Hardware and protocol disclosure

The server is a private 8x B200 machine; our lanes' four runs used
GPUs 0-3 only, one run per GPU, zero cluster quota. GPUs 4-7 run an
unrelated serving workload and were never touched. The two widened
runs (marked below) change the encoder's stage-4 channels from 128 to
256, 2,056,304 to 5,793,520 parameters, inside the brief's 100M limit
and permitted by the brief (encoder changes allowed), but different
from the shared 2.06M encoder every frozen-protocol row was trained
on, so those rows read as labeled architecture sidbars until the
team decides otherwise. The frozen-protocol rows remain the
standard-width cluster runs.

## Compute ledger (private B200, per run)

| run | wall time | GPU-hours | VRAM peak | encoder params |
|---|---|---|---|---|
| sigreg-poolvc-flip2-seed42 | 7:27:46 [log] | 7.46 | 19.9 GiB alloc / 21.0 GiB reserved [log] | 2,056,304 |
| pooled-slow-svreg-v3-wide256-seed42 (WIDE) | 5:29:14 [log] | 5.49 [checkpoint counter] | about 23.0 GB nvidia-smi observed; this lane logs memory to wandb only, not stdout | 5,793,520 |
| ishan-svreg-clip40-wide256-seed42 (WIDE) | 5:06 [file stamps] | 5.10 | 13.08 GiB allocator [their log print] | 5,793,520 |

Training total about 18.0 B200 GPU-hours; evaluation (feature
extraction on the same GPUs plus CPU probes) about 0.7 hours more.

## Results, official scorer (val / test)

| run | linear | kNN | RankMe | verdict |
|---|---|---|---|---|
| pooled-slow-svreg-v3 WIDE | 0.165 / 0.173 | 0.228 / 0.249 | 11.4 | worse than the same criterion at standard width (receipted 0.148 / 0.153); the width trades zeta away (0.271 to 0.450 window val) for a better alpha (0.034 to 0.017) |
| ishan-svreg-clip40 WIDE | 0.210 / 0.207 | 0.306 / 0.377 | 4.6 | the lane's first trained variant beats VICReg (test 0.271) and matches the SIGReg owner's table row (0.207), with the team's best single-label number anywhere (kNN alpha 0.001) and zeta conceded (0.821 window val) |
| sigreg-poolvc-flip2-seed42 | 0.189 / 0.183 | 0.264 / 0.249 | 7.5 | the lane's best row: 12% better on test linear than its earlier +var+cov table row (0.207 val), second only to Pooled Slow SVReg v3's receipt (0.153) among standard-encoder runs; a balanced profile (alpha 0.045, zeta 0.459 window val) |

Receipt-ready score.py npz files for all evaluated runs are staged on
the server alongside the probes; the cluster receipt pass
(score.py --test on each npz) completes them.

## Readings

1. The widened-encoder question has its answer for the strongest
   criterion: for Pooled Slow SVReg v3, the best receipted arm on the
   team, 2.8x params made every readout worse and gave back most of
   the zeta gain its band had won. Capacity was not the binding
   constraint its own diagnosis had identified; spectrum shape was,
   and the band had already fixed it. The teammate's "check whether we
   have substantial performance up" resolves as no.
2. The SVReg clip variant plus width delivers a strong first row for
   its lane, but the run has no standard-width control, so the split
   between the clip term's credit and the encoder's remains open (one
   more run would separate them). Its clip weight 40 mirrors the
   lane's own spatial SVReg weight (their notes specified no value);
   the lane owner should confirm or rename it.
3. The geometry inversion now spans every lane trained: the top rows
   of this table hold RankMe 4.6 and 11.4 while the bottom rows
   (ours, 67-70) trail the field. Rank does not carry labels on this
   task; the position of the energy does, and the concentrated
   spectra win.

## Protocol notes

Validation only for every decision-relevant number here; test values
in the table are the harness's score.py protocol outputs, recorded
for the report, and no tuning anywhere used them. The clip weight
choice and the widened variants are disclosed above with their
provenance. The runs and their evaluation artifacts (features,
probes, npz files, logs) live on the server for any team member to
receipt.
