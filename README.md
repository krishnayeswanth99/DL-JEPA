# Preventing Representation Collapse in a JEPA for Active Matter

Team JEPALovers · Deep Learning, Fall 2026 final project

A Joint-Embedding Predictive Architecture (JEPA) can reach zero loss by giving every input the same embedding. We design an anti-collapse criterion, **Pooled Slow SVReg**, for a JEPA trained from scratch on The Well's [`active_matter`](https://huggingface.co/datasets/polymathic-ai/active_matter) simulations. We compare it with VICReg, SIGReg and no anti-collapse term.

The encoder never sees the physical parameters. After training it is frozen, and a single linear layer and kNN regression predict α (active dipole strength) and ζ (steric alignment) from its embeddings.

## Results

Mean squared error on z-scored labels, averaged over α and ζ, from the official `score.py`. Lower is better. Brackets are 95% bootstrap intervals over test simulations. Every row uses the same encoder, 4-frame windows, 30 epochs and seed 42.

| Model | Val linear | Val kNN | Test linear | Test kNN | Artifacts |
| --- | ---: | ---: | ---: | ---: | --- |
| No anti-collapse | 0.2100 | 0.2463 | 0.2412 [0.174, 0.333] | 0.2787 [0.233, 0.328] | [files](results/a100/v6_baselines/noanti_v6/) |
| VICReg | 0.4290 | 0.3248 | 0.4220 [0.315, 0.531] | 0.3877 [0.306, 0.469] | [files](results/a100/v6_baselines/vicreg_v6/) |
| SIGReg | 0.2816 | 0.3586 | 0.3016 [0.238, 0.367] | 0.4511 [0.363, 0.537] | [files](results/a100/v6_baselines/sigreg_v6/) |
| Ours, without flip | 0.0703 | 0.0832 | 0.0681 [0.050, 0.090] | 0.0719 [0.053, 0.094] | [files](results/a100/ishan_v6_30ep/) |
| **Ours + flip (final model)** | **0.0596** | **0.0485** | **0.0516 [0.033, 0.077]** | **0.0543 [0.038, 0.075]** | [files](results/a100/exp_i_v6_flip05/) |

- **Criterion:** compare "Ours, without flip" with the baselines, since none of them use flip. Its test error is 3.5× (linear) and 3.9× (kNN) lower than the best baseline.
- **Flip:** the last two rows differ only in the flip term. It lowers both test errors by about 24%.
- **Per parameter:** the final model's test linear error is 0.029 for α and 0.074 for ζ.

**Improved after the presentation deadline.** Our leaderboard entry and presentation used an earlier model on the provided encoder (test 0.1255 linear, 0.2002 kNN, receipt `0f3755569d56`). As discussed with the course TA, we kept improving the model after that deadline by changing the encoder and adding flip invariance. All models in the table above, including the baselines, were trained after it.

### Baselines on the provided encoder

These are the earlier baseline runs, before we changed the encoder. All use 4 frames, 30 epochs and seed 42.

| Model | Val linear | Val kNN | Test linear | Test kNN | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| No anti-collapse ‡ | 0.661 | 0.624 | not scored | not scored | [notes](docs/arm-noanti-results.md) |
| VICReg | 0.2591 | 0.2406 | 0.2708 | 0.3073 | [notes](docs/VICREG_RESULTS.md), [training log](results/logs/jepa-55824.out) |
| SIGReg, weight 20 | 0.3132 | 0.4217 | 0.2693 | 0.5223 | [embeddings](results/a100/original_baselines/sigreg_seed42_ep29.npz), [training log](results/logs/sigreg-58470.out), [test log](results/logs/score-59734.out) |

‡ Scored with our own probe script instead of `score.py`, so it is not exactly comparable.

SIGReg uses weight 20 here and weight 1 in the main table, so the difference between those two rows is not due to the encoder alone.

### Collapse diagnostics

Measured on the pooled training embeddings, which are what the probes read.

| Model | Mean feature std | Variance in the top direction | RankMe |
| --- | ---: | ---: | ---: |
| No anti-collapse | 0.00003 | 80% | 25.4 |
| VICReg | 0.0008 | 85% | 28.4 |
| SIGReg | 0.00006 | 75% | 43.8 |
| Ours, without flip | 1.24 | 23% | 8.7 |
| Ours + flip | 1.19 | 22% | 9.3 |

The baselines lose almost all variation between clips once features are averaged over space. Our criterion acts on those pooled features directly. RankMe is higher for the collapsed models, so it does not track probe quality here. The probes standardize features, which is why a collapsed model can still score above chance.

## Method

### Criterion

Implemented in [`physics_jepa/pooled_slow_svreg.py`](physics_jepa/pooled_slow_svreg.py). It replaces the anti-collapse term λR(Z) and is added to the prediction loss, `2 × MSE`.

| Term | Weight | What it does |
| --- | ---: | --- |
| Token floor | 10 | Keeps the std of tokens *between clips* above 1.0 along random directions, so a fixed spatial pattern does not count as spread |
| Pooled floor | 10 | Keeps the std of the spatially averaged features above 0.5 along random directions |
| Relative band, all channels | 5 | Keeps each random direction's std within 0.7–1.5× the average, so no direction dominates |
| Relative band, slow channels | 5 | The same band on the last 32 of 128 channels |
| Slowness | 0.5 | Slow channels should change little from context to target, relative to their variance |
| Barlow Twins | 0.5 | Slow channels should agree between windows 12–24 frames apart in one simulation, with an off-diagonal weight of 0.2 |
| Spectral floor | 1 | Keeps pooled covariance eigenvalues 8–32 above 10% of the mean of the top 32 |
| Flip invariance | 0.5 | Pooled features of a randomly rotated or reflected window should match the original. Vector and tensor channels are transformed with the grid ([`active_matter_d4`](physics_jepa/model.py)) |

Pooled statistics use a queue of up to 512 rows that is reset after every optimizer step. The motivation is physical: α and ζ are constant within a simulation and unchanged by rotations and reflections.

### Encoder

The provided encoder is a five-stage ConvNeXt-style network that maps 11 channels × 4 frames × 224 × 224 to a 128 × 14 × 14 map. We make three changes, in [`physics_jepa/utils/model_utils.py`](physics_jepa/utils/model_utils.py), and retrain all baselines with them:

1. **Nematic-order input.** A 12th channel holds the eigenvalue gap of the orientation tensor. It is a fixed, label-free function of the input, computed before training noise is added.
2. **Late temporal fusion.** The last two time slices are merged after the 28 × 28 stage, not before it.
3. **Multiscale fusion.** The 28 × 28 features are pooled, projected and added to the final 14 × 14 map.

The encoder has 2,040,432 parameters (2,056,304 before the changes). The predictor is unchanged at 801,664.

## Reproduce

### 1. Environment

[`ENV.md`](ENV.md) has the full NYU HPC setup, including the container and tested versions (Python 3.12, torch 2.14.1+cu126). On another Linux machine with an NVIDIA GPU:

```bash
python -m pip install -r requirements.txt
```

### 2. Data

Set `THE_WELL_DATA_DIR` to the folder that contains (or will contain) `active_matter/`. The download is about 50 GB.

```bash
export THE_WELL_DATA_DIR=/path/to/data
hf download polymathic-ai/active_matter --repo-type dataset \
  --revision dc3e9135a75b4e5a0d979086219fc97fe668f7a3 \
  --local-dir "$THE_WELL_DATA_DIR/active_matter"
```

### 3. Train

```bash
bash scripts/run.sh final train
```

| Name | Model | Config |
| --- | --- | --- |
| `final` | Ours + flip | [config](configs/train_activematter_final.yaml) |
| `final_noflip` | Ours, without flip | [config](configs/train_activematter_final_noflip.yaml) |
| `vicreg` | VICReg baseline | [config](configs/train_activematter_vicreg_v6.yaml) |
| `sigreg` | SIGReg baseline | [config](configs/train_activematter_sigreg_v6.yaml) |
| `no_anticollapse` | Prediction loss only | [config](configs/train_activematter_noanti_v6.yaml) |

Outputs go to `runs/<name>/`, or to `RUN_ROOT` if you set it. Run the same command again to resume from the last finished epoch.

### 4. Evaluate

```bash
bash scripts/run.sh final evaluate
```

This is a separate process that loads the frozen encoder, exports embeddings and runs the probes. Official scores and receipts are written to `eval/validation.txt` and `eval/test.txt`. The ridge penalty and k are chosen on validation. Set `VALIDATION_ONLY=1` to leave the test split unscored.

### Evaluate the released weights

The final encoder (epoch 30, 8 MB) is in [`weights/ConvEncoder_29.pth`](weights/ConvEncoder_29.pth), so its scores can be checked without training:

```bash
python scripts/eval/eval_probe.py extract --repo . \
  --config configs/train_activematter_final.yaml --ckpt-dir weights \
  --data-dir "$THE_WELL_DATA_DIR/active_matter" \
  --out runs/released/eval --score-npz runs/released/eval/final.npz --batch-size 32
python score.py --test --data "$THE_WELL_DATA_DIR/active_matter" runs/released/eval/final.npz
```

### On the NYU cluster

Submit from the repository root. One job trains and evaluates, and it resumes if the node is preempted.

```bash
mkdir -p /scratch/$USER/logs
sbatch --job-name=final scripts/slurm/exp_1gpu.sbatch final
```

## Ablations

All use 4 frames, 30 epochs and seed 42 on the *provided* encoder, so compare them with each other and not with the main table.

| Variant | Val linear | Val kNN | Test linear | Test kNN |
| --- | ---: | ---: | ---: | ---: |
| [Without the spectral floor](results/b200/ishan_v3/) † | 0.1289 | 0.1510 | 0.1277 | 0.2015 |
| [Full criterion, no flip](results/b200/ishan_v2/) † | 0.1284 | 0.1472 | 0.1255 | 0.2002 |
| [+ flip 0.5](results/a100/exp_e_v2_flip05/) | 0.1327 | 0.1444 | 0.1295 | 0.1305 |
| [+ flip 1.0](results/a100/exp_f_v2_flip10/) | 0.1411 | 0.1426 | 0.1075 | 0.1227 |
| [+ flip 0.5, Barlow Twins lag 12–48](results/a100/exp_g_v2_flip05_lag48/) | 0.1149 | 0.1322 | 0.1377 | 0.1296 |
| [+ flip 0.5, rotated Barlow Twins pairs](results/a100/exp_h_v2_flip05_symbt/) | 0.1365 | 0.1342 | 0.1437 | 0.1351 |
| [64 slow channels](results/a100/exp_a_slow64/) | 0.1417 | 0.1836 | 0.1585 | 0.2563 |
| [64 slow channels, spectral floor on ranks 8–64](results/a100/exp_b_slow64_floor64/) | 0.1356 | 0.1824 | 0.1650 | 0.2489 |
| [96 slow channels](results/a100/exp_c_slow96/) | 0.1424 | 0.1640 | 0.1626 | 0.2788 |
| [64 slow channels + flip 0.5](results/a100/exp_d_slow64_flip05/) | 0.1268 | 0.1251 | 0.1192 | 0.1164 |

† Trained on a B200 GPU. The others used an A100.

- **Flip** mainly improves test kNN on this encoder (0.200 → 0.131).
- **A wider slow block** makes test kNN worse.
- **Longer lag, stronger flip and rotated pairs** show no reliable gain. On the final encoder, [adding the longer lag](results/a100/exp_j_v6_flip05_lag48/) gives 0.0528 / 0.0479 on validation and 0.0485 / 0.0581 on test. The intervals of its difference from the final model include zero on all four scores, so we keep the simpler model.

## Compute

One A100 40 GB per run, FP32 with no mixed precision, batch size 8 accumulated to 256.

| Model | GPU-hours | Peak memory |
| --- | ---: | ---: |
| No anti-collapse | 10.2 | 14.0 GB |
| VICReg | 10.6 | 14.0 GB |
| SIGReg | 10.0 | 15.5 GB |
| Ours + flip | 18.3 | 27.9 GB |

Our criterion costs more because each step also encodes a distant window and a flipped window. The training log of "Ours, without flip" is not in the repository. Metrics are tracked with Weights & Biases, offline by default.

## Reproducibility notes

- **Seed:** 42 for Python, NumPy and PyTorch in every run. The current code prints it at startup. Most of the saved logs, including the final model's, do not show it, because those runs used a version that set the seed without printing it. cuDNN may pick different kernels during training, so reruns can differ slightly. Evaluation uses deterministic cuDNN.
- **No pretrained weights and no other data.** Only the training split updates the encoder, and labels are used only by the probes.
- **Learning-rate warmup:** the configs request 2 epochs, but the code skips it for this dataset. Every model trained with 0 warmup steps.
- **SIGReg:** our baseline corrects two issues in the provided loss. It tests every spatial token instead of 8 flattened samples, and it draws new random directions at each step. Like the provided code, it omits the sample-size factor used in the official [LeJEPA code](https://github.com/rbalestr-lab/lejepa), so its weight is not directly comparable with LeJEPA's. The main table uses weight 1; the earlier run on the provided encoder used 20. We did not test weight 20, or a pooled version, with the final encoder, so this result may understate SIGReg.
- **Changes to the course codebase:** see [`docs/baseline.diff`](docs/baseline.diff), taken against commit `bb77f7b`.

## Limitations

- Each model has one training seed. The intervals cover the choice of test simulations, not variation between seeds.
- Validation has 24 simulations and test has 26, so small differences are not reliable.
- Test was scored for the ablations as well as the final model. The longer-lag variant has a slightly better validation average than the final model, which we chose for simplicity.
- The three encoder changes were screened with short runs only, so their individual effects are not established.

## Repository guide

| Path | Contents |
| --- | --- |
| [`physics_jepa/`](physics_jepa/) | Model, data loader, losses and training loop |
| [`configs/`](configs/) | Final, baseline and ablation configs |
| [`scripts/run.sh`](scripts/run.sh), [`scripts/slurm/`](scripts/slurm/) | Launchers |
| [`scripts/eval/eval_probe.py`](scripts/eval/eval_probe.py), [`score.py`](score.py) | Frozen-encoder evaluation and the official scorer |
| [`weights/`](weights/) | Frozen encoder of the final model |
| [`results/`](results/) | Embeddings, scores, receipts and logs |
| [`docs/`](docs/) | Detailed notes on the dataset, baselines and earlier versions |
| [`archive/`](archive/) | Early experiments, kept for reference |

## References

This repository builds on the code for [Representation Learning for Spatiotemporal Physical Systems](https://arxiv.org/abs/2603.13227). The criterion draws on [SVReg and slow features](https://arxiv.org/abs/2611.35007), [Barlow Twins](https://arxiv.org/abs/2103.03230) and [VICReg](https://arxiv.org/abs/2105.04906). SIGReg comes from [LeJEPA](https://arxiv.org/abs/2511.08544), and [RankMe](https://arxiv.org/abs/2210.02885) is used as a diagnostic.
