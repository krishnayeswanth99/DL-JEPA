# Pooled Slow SVReg v2: Design, Math, and Run Notes

## Summary

Pooled Slow SVReg v2 replaces the baseline VICReg variance and covariance terms with three regularisers: a sliced variance floor on sample-centred tokens, a sliced variance floor on mean-pooled clip embeddings, and a variance-normalised slowness term on 16 channels. It keeps the baseline encoder, predictor, data pipeline and prediction loss unchanged.

v2 exists because v1 collapsed on the cluster around step 170: every clip received nearly the same pooled embedding while the loss looked healthy. v2 closes the three loopholes behind that collapse. A CPU stress test reproduces the v1 collapse and shows v2 staying stable on the same seed and data.

The cluster run `pooled-slow-svreg-v2` trained without collapse on the train split (pooled_std about 1.4, both floors near 0). Validation behaves differently: val loss bottoms out near epoch 10 and then rises, and val pooled_std is about 0.17. Linear and kNN probe results are still pending, so whether the representation is useful is an open question.

| Item | Location |
| --- | --- |
| Loss module | `physics_jepa/pooled_slow_svreg.py` (`PooledSlowSVRegLoss`) |
| Trainer wiring | `physics_jepa/train.py`, `physics_jepa/train_jepa.py` |
| Config | `configs/train_activematter_pooled_slow_svreg.yaml`, selected by `model.loss=pooled_slow_svreg` |
| Working copy | `Z:\DSGA-1008\pooled_slow_svreg_v2` (diffs: `_full.diff`, `_incremental.diff`) |
| Stress test | `tests/collapse_test.py` with `collapse_test_v1.log`, `collapse_test_v2.log` |

## Motivation

### Collapse in the baseline JEPA

The baseline encodes a 4-frame context window and the next 4-frame target window with one shared `ConvEncoder` (no EMA target, no stop-gradient), producing a (128, 14, 14) feature map. A `ConvPredictor` maps the context map to a predicted target map, and the prediction loss is the MSE between them. A constant encoder output makes that MSE exactly 0, so the prediction loss alone always has a collapsed minimum. An anti-collapse term R(Z) is needed to rule it out, and the project asks for a new choice of R(Z) compared against VICReg, SIGReg and no term.

### Why SVReg

SVReg (Ren et al. 2026, "The Content-Geometry Tradeoff in World Models") is a sliced variance floor: project the embeddings onto random unit directions and penalise any direction whose standard deviation falls below a floor gamma. It has three properties that suit this setup.

- It is a floor, not a target. Directions already spread out receive no gradient, so the regulariser does not force a fixed distribution the way SIGReg's Gaussian matching does.
- Random directions cover all of feature space, not only the coordinate axes. Per-channel variance terms (VICReg's std term) can be satisfied by a few correlated channels; sliced directions see that.
- Cost is one (N, 128) by (128, 512) matrix product per step, with no 128 by 128 covariance.

### Why pooled and slow

The probes never see tokens. Evaluation mean-pools the (128, 14, 14) map to a 128-d vector per clip and regresses alpha and zeta from it with a linear layer or kNN. A floor on token rows alone can be met while the pooled vectors of different clips are identical, which is exactly what happened in v1. The pooled floor puts the anti-collapse pressure on the quantity the probes use.

Alpha and zeta are constant along a trajectory, so information about them should change little between a context window and the next target window. The slowness term asks a small block of channels to agree between context and target, normalised by their spread so the block cannot cheat by shrinking. The intent is a set of channels that carries trajectory-level physical parameters rather than frame-level detail.

## The objective and its terms

The total loss for one micro-batch is a weighted sum of four terms, with the defaults shown:

$$
\mathcal{L} = 2\,\mathcal{L}_{\text{pred}} + 10\,R_{\text{tok}} + 10\,R_{\text{glob}} + 0.5\,R_{\text{slow}}
$$

### Notation

- One micro-batch holds B = 8 clips. The encoder maps the context and target windows to Z_ctx and Z_tgt, each of shape (B, 128, 1, 14, 14), so every clip has P = 196 token positions.
- The two are stacked into E = [Z_tgt; Z_ctx] with 2B = 16 rows. Both floors act on E, so they regularise context and target embeddings, not the predictor output.
- Each call draws K = 512 random unit directions u_1 ... u_K in R^128 from the global PyTorch RNG (seeded with 42). The token and pooled floors share the same directions within a step.

### Sliced variance floor (shared building block)

For a set of N rows z_1 ... z_N in R^128 and floor gamma:

$$
R(Z;\gamma) = \frac{1}{K}\sum_{k=1}^{K} \Big[\max\big(0,\; \gamma - \sqrt{\operatorname{Var}_n(u_k^\top z_n) + \epsilon}\big)\Big]^2, \qquad \epsilon = 10^{-4}
$$

The variance is the biased (population) variance over the N rows. A direction with spread above gamma contributes 0 and receives no gradient. A fully collapsed set of rows scores close to gamma squared, so the maximum is 1.0 for the token floor (gamma 1.0) and 0.25 for the pooled floor (gamma 0.5). The epsilon keeps the square root differentiable; its smoothing only matters below a spread of about 0.01.

### Prediction loss

$$
\mathcal{L}_{\text{pred}} = \operatorname{MSE}\big(g(Z_{\text{ctx}}),\, Z_{\text{tgt}}\big)
$$

This is the baseline's prediction loss unchanged: elementwise MSE over the full (B, 128, 1, 14, 14) maps, weighted by `sim_coeff = 2` as in the VICReg baseline. It is logged as `repr_loss`.

### Token floor on sample-centred tokens

At each token position p, subtract the mean over the 16 clips of the micro-batch, then apply the floor to all 16 x 196 = 3,136 centred token rows:

$$
\tilde z_{i,p} = z_{i,p} - \frac{1}{2B}\sum_{j=1}^{2B} z_{j,p}, \qquad R_{\text{tok}} = R\big(\{\tilde z_{i,p}\};\, \gamma_{\text{tok}} = 1.0\big)
$$

Because the rows are centred per position, the variance along u equals the between-clip variance averaged over positions. Any pattern that is the same for every clip, such as a fixed spatial map produced by padding effects, is removed by the centring and contributes nothing. The floor can only be met by features that differ between clips at the same location.

### Pooled floor with the queue

Mean-pool each of the 16 maps over (t, h, w) to get pooled vectors p_i in R^128. These are the features the probes see. Sixteen rows give a noisy variance estimate, so the module keeps a queue Q of detached pooled rows from earlier micro-batches of the same gradient-accumulation window:

$$
g = R\big(\{p_i\}_{i=1}^{2B} \cup Q;\; \gamma_{\text{glob}} = 0.5\big), \qquad k = \frac{n_{\text{rows}}}{n_{\text{live}}} = \frac{2B + |Q|}{2B}
$$

$$
R_{\text{glob}} = g + (k-1)\,\big(g - \operatorname{sg}(g)\big) \quad\Rightarrow\quad \text{value} = g, \;\; \nabla R_{\text{glob}} = k\,\nabla g
$$

Here sg is stop-gradient. The queue rows carry no gradient, so with 16 live rows out of N the live rows' share of the variance gradient is about 16/N. Multiplying the gradient by k restores the strength a floor computed on all rows with gradient would have, while the logged value stays the true g.

Queue mechanics:

- Each forward pass pushes its 16 pooled rows; the queue holds at most `queue_rows = 512` rows, which is one full accumulation window (32 micro-batches of 16 rows at target global batch 256).
- The trainer calls `reset_queue()` after every `optimizer.step()`, and before and after validation. Weights do not change inside a window, so queued rows are not stale.
- The term is 0 until the live rows plus queue reach `min_glob_rows = 32`, that is, from the second micro-batch of each window.

### Slowness term

Take the last 16 of the 128 pooled channels as the slow block (channels 113 to 128, `pooled[:, -16:]` in code), and split them into the 8 context and 8 target rows of the same clips:

$$
R_{\text{slow}} = \frac{\frac{1}{B}\sum_{i=1}^{B} \lVert b^{\text{ctx}}_i - b^{\text{tgt}}_i \rVert^2}{2\,\operatorname{tr}\operatorname{Var}(b) + 10^{-6}}
$$

The variance in the denominator is taken over the 16 live rows only. If context and target slow features were independent draws from the same distribution, the numerator would equal 2 tr Var(b) and the ratio would be 1. A value of 0 means each clip's slow features are identical across its context and target windows. Because the term is a ratio, shrinking the slow block toward a constant does not lower it: the denominator shrinks just as fast and pushes back. The form follows the slowness objective in the same paper (Eq. 2).

## Hyperparameters and defaults

All loss settings live under `train.pooled_slow_svreg` in the config and can be overridden on the command line, for example `train.pooled_slow_svreg.lam_glob=30`. The defaults below are the values used in the `pooled-slow-svreg-v2` run.

| Parameter | Default | v1 default | Role | Suggested sweep |
| --- | --- | --- | --- | --- |
| `sim_coeff` (in `train`) | 2 | 2 | Weight of the prediction MSE, same as the baselines | fixed |
| `lam_tok` | 10.0 | 10.0 | Weight of the token floor | 3, 10, 30 |
| `lam_glob` | 10.0 | 10.0 | Weight of the pooled floor | 3, 10, 30 |
| `beta` | 0.5 | 1.0 | Weight of the slowness term; 0 disables it | 0.25, 0.5, 1 |
| `gamma_tok` | 1.0 | 1.0 | Std floor on sample-centred tokens | fixed |
| `gamma_glob` | 0.5 | 0.5 | Std floor on pooled vectors; max logged `svreg_glob` is 0.25 | 0.25, 0.5, 1 |
| `num_dirs` | 512 | 512 | Random directions per step | fixed |
| `num_slow` | 16 | 16 | Size of the slow block (last 16 of 128 channels) | fixed |
| `queue_rows` | 512 | 512 | Pooled rows kept per accumulation window (32 x 16) | fixed |
| `min_glob_rows` | 32 | 128 | Rows needed before the pooled floor turns on | fixed |

The rest of the training config matches the baseline `train_activematter_fall26.yaml`: ConvEncoder dims [16, 32, 64, 128, 128] with [3, 3, 3, 9, 3] residual blocks, 4-frame windows, 30 epochs, batch 8 with target global batch 256 (32 accumulation steps), AdamW lr 1e-3 with weight decay 0.05, cosine schedule with 2 warmup epochs to a minimum of 1e-6, and input noise std 1.0 during training. The keys `std_coeff`, `cov_coeff`, `bcs_coeff` and `num_slices` remain in the file but are unused with this loss.

## The v1 collapse and how v2 fixes it

### Symptoms

From around step 170 of the v1 run, the encoder gave every clip nearly the same pooled vector while the loss curves looked like successful training:

- `svreg_glob` climbed toward its 0.25 maximum, reaching about 0.19 on train and 0.23 on val. Inverting the floor, (0.5 - s)^2 = 0.19 to 0.23 means a pooled spread s of only about 0.02 to 0.06 per direction.
- `repr_loss` and `svreg_tok` both fell to about 0, so the prediction was trivially easy and the token floor was satisfied.
- `svreg_glob` dropped to exactly 0 at the first logged step of each epoch. Those points were taken right after a queue reset, when the pooled floor was still switched off.

The hinge was not saturated: a spread of 0.02 to 0.06 is above the 0.01 smoothing scale, so the pooled floor still had gradient. It was outweighed, not switched off.

### Three causes and the v2 fix for each

| # | v1 cause | Why it allowed collapse | v2 fix |
| --- | --- | --- | --- |
| 1 | Token floor measured spread over all tokens of all clips | A fixed, input-independent spatial pattern (different at each of the 196 positions, identical for every clip) meets the floor. It is perfectly predictable, so `repr_loss` goes to 0, and every clip pools to the same vector. A conv encoder can build such a pattern from zero-padding effects. | Centre tokens per position across the clips of the micro-batch before measuring spread. A fixed pattern is removed by the centring and scores zero spread. |
| 2 | Pooled floor about 32x weaker than its weight | Each micro-batch had 16 live rows next to up to about 500 detached queue rows, so a live row's share of the variance gradient was roughly 1/32 on average. `lam_glob = 10` acted like roughly 0.3. The floor was also off for the first 7 micro-batches of every window (`min_glob_rows = 128`). | Multiply the pooled-floor gradient by k = all rows / live rows, keeping the logged value unchanged. Lower `min_glob_rows` to 32 so the floor is on from the second micro-batch. |
| 3 | Slowness denominator taken mostly from detached queue rows | The "keep the slow block spread out" part of the ratio carried almost no gradient, so the term behaved like an unnormalised pull of the slow channels toward a constant, which feeds collapse. | Normalise by the variance of the 16 live rows only, so the denominator has full gradient. Lower the default `beta` from 1.0 to 0.5. |

v2 also adds two diagnostics, `pooled_std` and `tok_between_std`, so the same failure shows up as a falling curve long before `svreg_glob` reaches its ceiling.

### CPU stress test

`tests/collapse_test.py` builds a small conv encoder that is given coordinate channels, which makes an input-independent spatial pattern easy to learn. Each of 64 synthetic trajectories has one constant parameter buried in noise of std 1.0, context and target get independent noise, and training uses 16 accumulation steps with seed 42. Both versions run 250 optimizer steps on identical data.

| Step | v1 pooled_std | v1 svreg_glob | v1 repr | v2 pooled_std | v2 svreg_glob | v2 repr |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.017 | 0.235 | 0.014 | 0.019 | 0.235 | 0.014 |
| 30 | 0.618 | 0.046 | 0.604 | 1.016 | 0.024 | 0.696 |
| 100 | 0.282 | 0.094 | 0.049 | 1.009 | 0.013 | 0.501 |
| 170 | 0.188 | 0.130 | 0.019 | 0.989 | 0.016 | 0.412 |
| 249 | 0.185 | 0.123 | 0.012 | 0.949 | 0.011 | 0.261 |

v1 reproduces the cluster failure: pooled spread peaks near step 30 and then decays while `repr_loss` falls toward 0 and `svreg_glob` climbs. v2 holds pooled spread between 0.88 and 1.12 from step 30 onward. The `probe_R2` column in the logs is a least-squares fit with more features than samples and should be ignored.

## Logged metrics and how to read them

The single most informative curve is `pooled_std`: it measures directly whether different clips get different probe features. Train metrics are means over each 100-micro-batch report window (`report_every: 100`); val metrics are means over all val micro-batches at the end of each epoch.

| Metric | Definition | Healthy | Collapse warning |
| --- | --- | --- | --- |
| `pooled_std` | Std of the 16 pooled vectors in the micro-batch, per channel, averaged over channels | Flat or growing, well above 0 | Steady fall toward 0 |
| `tok_between_std` | Per-channel std of the sample-centred tokens (spread between clips at the same position) | Well above 0 | Falls toward 0 |
| `svreg_glob` | Logged value g of the pooled floor; 0 to 0.25 | Low, under about 0.05 | Climbs toward 0.25 |
| `svreg_tok` | Token floor on centred tokens; 0 to 1.0 | Falls toward 0 | Rises |
| `repr_loss` | Prediction MSE | Rises early, then decreases slowly, stays clearly above 0 | Drops to about 0 |
| `slow_loss` | Slowness ratio; 1 = no more similar than random pairs, 0 = identical | Well below 1 | Not a collapse signal by itself |
| `glob_rows` | Live plus queued pooled rows used by the pooled floor | Train: averages a few hundred, with dips; val: about 512 | Not a health signal |
| `loss` | Weighted total | Falls | Not reliable alone: v1's total looked fine while collapsing |
| `gpu/hours`, `gpu/peak_mem_gb` | Cumulative GPU-hours (kept across requeues in `last.pt`) and peak memory per epoch | About 0.3 h per epoch and 14 GB on the VICReg baseline | Not a health signal |

### Reading the queue-driven curves

- `glob_rows` follows a sawtooth inside every accumulation window: 16, 32, 48 ... up to 512, then back to 16 when `reset_queue()` runs after `optimizer.step()`. Averaged over a report window it sits in the low hundreds.
- Dips in `train/glob_rows` and drops to exactly 0 in `train/svreg_glob` at the first logged step of each epoch are expected. That point averages a single micro-batch taken right after the queue was cleared around validation, so only 16 rows exist and the floor is below `min_glob_rows`. They are not instability.
- During validation there is no optimizer step, so the queue fills once and then stays at 512 rows as a rolling window. Val `svreg_glob` is therefore estimated on 32 consecutive val micro-batches, while val `pooled_std` and `svreg_tok` are measured within one micro-batch of 8 clips.

### Diagnostics that depend on batch composition

`pooled_std`, `tok_between_std` and `svreg_tok` measure spread between the clips that share a micro-batch. If those clips are similar, for example consecutive overlapping windows from one trajectory, the metrics read low even for a healthy encoder. Train batches are shuffled across all 12,950 windows. Comparing train and val values of these metrics is only fair if val batches mix trajectories in the same way.

## Compliance with the project rules

The change is confined to the anti-collapse term R(Z), which is what the brief asks each setup to vary. Everything else matches the fall26 baseline configuration.

| Rule (project.pdf) | How v2 meets it |
| --- | --- |
| Change only the anti-collapse term | Same `ConvEncoder` (dims [16, 32, 64, 128, 128], blocks [3, 3, 3, 9, 3]), same `ConvPredictor`, same prediction MSE with `sim_coeff = 2`, same optimiser, schedule, epochs, batch size and input noise as `train_activematter_fall26.yaml`. Only the VICReg std and cov terms are replaced. |
| Train from scratch | No pretrained weights are loaded; the encoder and predictor are randomly initialised. |
| No labels in encoder training | `include_labels: false`. The loss uses only context and target embeddings; alpha and zeta are never read. The slowness term relies on the fact that both windows come from the same trajectory, which is part of the unlabelled data. |
| Train split only for training | Gradients come only from the train loader. The val loss is computed under `torch.no_grad()` for monitoring. |
| Under 100M parameters | About 2.86M (encoder 2.06M, predictor 0.80M). The loss module has no parameters. |
| Val for selection, test once | The eval script selects probe settings on val and reports test once with the selected settings. |
| Frozen-encoder linear and kNN probes on mean-pooled features | Unchanged; the pooled floor targets exactly those mean-pooled features. |
| Seed 42 | `train_jepa.py` seeds `random`, `numpy` and `torch` (all CUDA devices) with 42. The random SVReg directions come from the same global torch RNG, so they are reproducible given the seed. |

cuDNN is not set to deterministic mode, so two runs with seed 42 can still differ slightly on GPU. This is the same for all four setups.

## Observed v2 run and open questions

The train side of `pooled-slow-svreg-v2` shows no collapse, but the val curves diverge from train after about epoch 10, and probe results are not in yet. Values below are read from the W&B screenshots of the run.

| Metric | Train | Val |
| --- | --- | --- |
| `pooled_std` | about 1.4, stable | about 0.17 |
| `svreg_glob`, `svreg_tok` | both near 0 | `svreg_tok` rises from 0.26 to 0.33 after epoch 10 |
| `repr_loss` | smooth decrease | not yet compared |
| `loss` | decreasing | minimum near epoch 10, then rises from 3.40 to 3.90 |

### What the numbers suggest

- The val loss rise is mostly the token floor. A 0.07 rise in `svreg_tok` times `lam_tok = 10` adds 0.70, more than the total rise of 0.50, so the other val terms fell slightly over the same period. That points at between-clip token spread on val, not at the predictor overfitting.
- The train and val diagnostics are not measured under the same conditions, so the 8x gap in `pooled_std` may be partly an artefact. Train inputs carry Gaussian noise of std 1.0 and val inputs carry none, and noise alone adds clip-to-clip spread. If the val loader is not shuffled, each val micro-batch holds 8 consecutive, heavily overlapping windows of one trajectory, which would make within-batch spread small regardless of encoder quality.
- A real generalisation gap is also possible. The encoder sees 175 training trajectories covering the 45 (alpha, zeta) combinations, and val uses 24 different trajectories. The VICReg baseline showed a similar pattern in its covariance term, where val rose while train fell, and still reached a linear test MSE of 0.270 and a kNN test MSE of 0.338.

### Open questions

- [ ] Probe results: linear and kNN val and test MSE from `eval_probe.py` and the official `score.py`, compared with VICReg (linear val 0.262, kNN val 0.227). This decides whether v2 is useful.
- [ ] Fair val spread: compute per-channel std and RankMe of the mean-pooled val features from the eval `.npz` (whole val split, no input noise). Compare with VICReg's RankMe of 34.3 on val.
- [ ] Val batch composition: check whether `get_val_dataloader_from_cfg` in `physics_jepa/data.py` shuffles. If not, val `pooled_std` and `svreg_tok` are measured within one trajectory and are not comparable to train.
- [ ] Checkpoint choice: checkpoints are saved every 2 epochs (epochs 1, 3, ..., 29). Probing the epoch 9 or 11 checkpoint against epoch 29 on val shows whether the post-epoch-10 val rise costs probe accuracy. Selection must use val only.
- [ ] Val `svreg_glob` and `slow_loss` values were not in the screenshots. Val `svreg_glob` uses 512 rows across many trajectories, so it is the fairest val collapse check available in the existing logs.
- [ ] If probes are weak: sweep `lam_glob` (3, 10, 30), `gamma_glob` (0.25, 0.5, 1) and `beta` (0, 0.5) under new run names, so earlier `last.pt` files are not resumed.
