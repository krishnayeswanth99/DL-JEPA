# Ishan · Active Matter JEPA

Both experiments build on Pooled Slow SVReg v3. The encoder learns from four-frame windows using the training split, with α and ζ reserved for frozen-encoder scoring.

| Version | Additions to Pooled Slow SVReg v3 | Default output |
| --- | --- | --- |
| [`ishan_v2`](configs/train_activematter_ishan_v2.yaml) | Barlow Twins on distant windows plus a spectral floor | `runs/ishan_v2/` |
| [`ishan_v3`](configs/train_activematter_ishan_v3.yaml) | Barlow Twins on distant windows | `runs/ishan_v3/` |

## Setup on the GPU machine

Use Linux, Python 3.11, and a CUDA-enabled PyTorch environment on one NVIDIA GPU. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'
export THE_WELL_DATA_DIR=/absolute/path/to/well
```

`THE_WELL_DATA_DIR` is the parent of `active_matter`. The expected dataset folders are `active_matter/data/train`, `active_matter/data/valid`, and `active_matter/data/test`. To fetch the version used in the project, run this with the Hugging Face CLI.

```bash
hf download polymathic-ai/active_matter --repo-type dataset \
  --revision dc3e9135a75b4e5a0d979086219fc97fe668f7a3 \
  --local-dir "$THE_WELL_DATA_DIR/active_matter"
```

## Train and evaluate

```bash
bash scripts/run_ishan.sh ishan_v2 train
bash scripts/run_ishan.sh ishan_v2 evaluate

bash scripts/run_ishan.sh ishan_v3 train
bash scripts/run_ishan.sh ishan_v3 evaluate
```

- `train` uses the selected config, runs 30 epochs, and resumes from `last.pt` when you rerun it in the same output directory. Both versions run from this folder.
- Run `evaluate` after choosing the final model. It freezes the encoder, exports embeddings, runs the probes, and saves the course scorer's validation and test receipts.
- Set `CUDA_VISIBLE_DEVICES` to select a GPU and `ISHAN_RUN_ROOT` to an absolute output path if you want the files on another disk. Use a distinct output path per version or concurrent run. W&B logs locally by default.

## Output files

The launcher writes to `runs/<version>/` by default.

| Path relative to the output folder | Contents |
| --- | --- |
| `train.log`, `wandb/` | Console and experiment logs |
| `checkpoints/active_matter-4frames-cnn-jepa-<version>/` | Encoder and predictor snapshots, plus `last.pt` for restart |
| `eval/<version>.npz` | Frozen features in the format expected by `score.py` |
| `eval/results.json` | Linear and kNN probe results and diagnostics |
| `eval/validation.txt`, `eval/test.txt` | Official MSE scores and receipts |

## Repository guide

- [`physics_jepa/`](physics_jepa/) contains the model, data loader, and training losses. [`scripts/eval/`](scripts/eval/) contains the frozen-encoder evaluator.
- [`docs/`](docs/) keeps [v3 results](docs/POOLED_SLOW_SVREG_V3_RESULTS.md), earlier results, [plain SVReg diagnostics](docs/plain_svreg/), and the [project plan](docs/project/project_plan.txt). The [project brief](project.pdf) is at the root, and [`papers/`](papers/) holds the references.
- [`archive/nyu_burst/`](archive/nyu_burst/) contains the original NYU-specific launchers and plain SVReg experiments for reference. Use the commands above for the GPU handoff.

The baseline code comes from [Representation Learning for Spatiotemporal Physical Systems](https://arxiv.org/abs/2603.13227).
