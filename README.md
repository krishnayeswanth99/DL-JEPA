# Ishan · Active Matter JEPA

The Ishan editions below build on Pooled Slow SVReg v3 and learn from four-frame windows on the training split unless indicated. The α and ζ labels are used for frozen-encoder scoring.

| Version | Additions to Pooled Slow SVReg v3 | Default output |
| --- | --- | --- |
| [`ishan_v2`](configs/train_activematter_ishan_v2.yaml) | Barlow Twins on distant windows plus a spectral floor | `runs/ishan_v2/` |
| [`ishan_v3`](configs/train_activematter_ishan_v3.yaml) | Barlow Twins on distant windows | `runs/ishan_v3/` |
| [`ishan_v4`](configs/train_activematter_ishan_v4.yaml) | Barlow Twins on distant windows plus a gated residual predictor | `runs/ishan_v4/` |
| [`ishan_v5`](configs/train_activematter_ishan_v5.yaml) | Ishan v2 with a nematic-order input and 28×28-to-14×14 feature fusion | `runs/ishan_v5/` |
| [`ishan_v6`](configs/train_activematter_ishan_v6.yaml) | Ishan v5 with temporal fusion after the 28×28 stage | `runs/ishan_v6/` |
| [`ishan_v7`](configs/train_activematter_ishan_v7.yaml) | Ishan v2 with a nematic-order input | `runs/ishan_v7/` |
| [`ishan_v8`](configs/train_activematter_ishan_v8.yaml) | Ishan v6 with 16-frame context and target windows | `runs/ishan_v8/` |

## What to compare

- **Ishan v2 vs. v3** measures what the spectral floor adds to Barlow Twins.
- **Ishan v4 vs. v3** measures what the gate adds. It copies the current embedding and learns how much correction to add per channel, starting at 0.1. This may help preserve α and ζ across clips, but relying too much on copying could hide changes in the flow. Its effect on this dataset is unmeasured. [Slow SVReg paper](https://arxiv.org/abs/2611.35007)
- Compare **v7 vs. v2** for nematic order, **v5 vs. v7** for multiscale fusion, and **v6 vs. v5** for delayed temporal fusion. The input channel is the orientation tensor's eigenvalue gap, computed before Gaussian noise is added to the raw fields.
- Compare the linear and kNN MSE in each run's `eval/validation.txt`, including the separate α and ζ errors. Lower is better. Use the test receipts for final reporting after the configurations are fixed.

## GPU quick start

Open a terminal in the `Ishan` folder and pass the version you want to the shared launcher.

### 1. Set up Python and the dataset

Activate a Python 3.11 environment with CUDA-enabled PyTorch on a Linux machine with one NVIDIA GPU. Replace `/path/to/well-data` with a directory on that machine.

```bash
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'
export THE_WELL_DATA_DIR="/path/to/well-data"
```

`THE_WELL_DATA_DIR` points to the parent of `active_matter`. If you already have the dataset, use the directory containing `active_matter/data/train`, `active_matter/data/valid`, and `active_matter/data/test`. Otherwise, download the project's pinned dataset with the Hugging Face CLI.

```bash
hf download polymathic-ai/active_matter --repo-type dataset \
  --revision dc3e9135a75b4e5a0d979086219fc97fe668f7a3 \
  --local-dir "$THE_WELL_DATA_DIR/active_matter"
```

### 2. Train an edition

```bash
bash scripts/run_ishan.sh ishan_v7 train
```

Training defaults to 30 epochs. Set `ISHAN_NUM_EPOCHS` for a shorter run and use a separate `ISHAN_RUN_ROOT` for its checkpoints. If the job stops, rerun with the same settings and output path to resume from `last.pt`. W&B logs locally by default.

### 3. Evaluate the completed run

Once training is complete and the configuration is fixed, evaluate the run. The launcher freezes the encoder, exports embeddings, runs the linear and kNN probes, and saves validation and test receipts.

For screening, set `ISHAN_VALIDATION_ONLY=1` and use the same `ISHAN_NUM_EPOCHS` and `ISHAN_RUN_ROOT` as in training.

```bash
bash scripts/run_ishan.sh ishan_v7 evaluate
```

Set `CUDA_VISIBLE_DEVICES` to select a GPU. Set `ISHAN_RUN_ROOT` to an absolute path to store outputs on another disk, and use the same path for training and evaluation. Give each version or concurrent run its own output path.

## Output files

Look in `runs/<version>/` by default. The official scores are in `eval/validation.txt` and `eval/test.txt` inside that folder.

| Path relative to the output folder | Contents |
| --- | --- |
| `train.log`, `wandb/` | Console and experiment logs |
| `checkpoints/active_matter-4frames-cnn-jepa-<version>/` | Encoder and predictor snapshots, plus `last.pt` for restart |
| `eval/<version>.npz` | Frozen features in the format expected by `score.py` |
| `eval/results.json` | Linear and kNN probe results and diagnostics |
| `eval/validation.txt`, `eval/test.txt` | Official MSE scores and receipts |

## Repository guide

- [`physics_jepa/`](physics_jepa/) contains the model, data loader, and training losses. [`scripts/eval/`](scripts/eval/) contains the frozen-encoder evaluator.
- [`docs/`](docs/) keeps the [Pooled Slow SVReg v3 results](docs/POOLED_SLOW_SVREG_V3_RESULTS.md), earlier results, [plain SVReg diagnostics](docs/plain_svreg/), and the [project plan](docs/project/project_plan.txt). The [project brief](project.pdf) is at the root, and [`papers/`](papers/) holds the references.
- [`archive/nyu_burst/`](archive/nyu_burst/) contains the original NYU-specific launchers and plain SVReg experiments for reference. Use the commands above for the GPU handoff.

The baseline code comes from [Representation Learning for Spatiotemporal Physical Systems](https://arxiv.org/abs/2603.13227).
