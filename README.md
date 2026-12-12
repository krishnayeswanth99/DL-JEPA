# Ishan · Active Matter JEPA

The GPU handoff covers the three Ishan editions below. All build on Pooled Slow SVReg v3 and learn from four-frame windows on the training split. The α and ζ labels are used for frozen-encoder scoring.

| Version | Additions to Pooled Slow SVReg v3 | Default output |
| --- | --- | --- |
| [`ishan_v2`](configs/train_activematter_ishan_v2.yaml) | Barlow Twins on distant windows plus a spectral floor | `runs/ishan_v2/` |
| [`ishan_v3`](configs/train_activematter_ishan_v3.yaml) | Barlow Twins on distant windows | `runs/ishan_v3/` |
| [`ishan_v4`](configs/train_activematter_ishan_v4.yaml) | Barlow Twins on distant windows plus a gated residual predictor | `runs/ishan_v4/` |

## What to compare

- **Ishan v2 vs. v3** measures what the spectral floor adds to Barlow Twins.
- **Ishan v4 vs. v3** measures what the gate adds. It copies the current embedding and learns how much correction to add per channel, starting at 0.1. This may help preserve α and ζ across clips, but relying too much on copying could hide changes in the flow. Its effect on this dataset is unmeasured. [Slow SVReg paper](https://arxiv.org/abs/2611.35007)
- Compare the linear and kNN MSE in each run's `eval/validation.txt`, including the separate α and ζ errors. Lower is better. Use the test receipts for final reporting after the configurations are fixed.

## GPU quick start

Open a terminal in the `Ishan` folder and use the shared launcher for the three editions.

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

### 2. Train all three versions

```bash
bash scripts/run_ishan.sh ishan_v2 train &&
bash scripts/run_ishan.sh ishan_v3 train &&
bash scripts/run_ishan.sh ishan_v4 train
```

Training runs for 30 epochs. If the job stops, rerun the same command with the same output path to resume from `last.pt`. W&B logs locally by default.

### 3. Evaluate the completed runs

Once training is complete and the configurations are fixed, evaluate the three runs. The launcher freezes each encoder, exports embeddings, runs the linear and kNN probes, and saves validation and test receipts.

```bash
bash scripts/run_ishan.sh ishan_v2 evaluate &&
bash scripts/run_ishan.sh ishan_v3 evaluate &&
bash scripts/run_ishan.sh ishan_v4 evaluate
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
