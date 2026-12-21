# Cluster Environment (NYU HPC Cloud Bursting, Fall 2026)

Verified end-to-end on 2026-12-04 (import pre-flight + 1-epoch smoke run on A100, job 55718).
Built by Beibarys Nyussupov with agent assistance; reproduce with the commands below.

## Summary

| Component | Value |
|---|---|
| Cluster | ood.burst.hpc.nyu.edu (Open OnDemand only; VPN required off-campus) |
| Slurm account | ds_ga_1008_002-2026fa |
| CPU partition (setup, downloads) | n2c48m24, 0 GPUs |
| GPU partition (training) | c12m85-a100-1, 1 x A100 40GB |
| Container image | /share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif |
| Container runtime | singularity (v3 name; NOT "apptainer" on this cluster) |
| Python (in image) | 3.12 |
| torch | 2.14.1+cu126 (from the PyTorch cu126 index — never PyPI) |
| torchvision | 0.29.1+cu126 (must match torch's exact release train, see below) |
| Writable layer | /scratch/$USER/overlay-jepa.ext3 (10 GB ext3 from /share/apps/overlay-fs-ext3 templates) |
| pip target | user site: /home/$USER/.local (executables land in /home/$USER/.local/bin) |

## One-time environment build (CPU node, from a OOD JupyterLab terminal)

```bash
cd /scratch/$USER
[ -f overlay-jepa.ext3 ] || { cp /share/apps/overlay-fs-ext3/overlay-10GB-400K.ext3.gz overlay-jepa.ext3.gz && gunzip -f overlay-jepa.ext3.gz; }
export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
singularity exec --overlay /scratch/$USER/overlay-jepa.ext3 $SIF /bin/bash -c '
  pip install --no-cache-dir --break-system-packages torch torchvision --index-url https://download.pytorch.org/whl/cu126
  pip install --no-cache-dir --break-system-packages -r requirements.txt
  pip install --no-cache-dir --break-system-packages matplotlib   # deliberate add: report figures; NOT in the baseline requirements.txt
  cd /scratch/$USER/DL-JEPA
  python3 -c "import physics_jepa.train_jepa, timm; from torchvision.ops import nms; import torch; print(\"ENV OK\", torch.__version__)"
'
```

## Hard-won rules (do not deviate without a written reason)

1. **Build environments from the repo's manifest verbatim** (`pip install -r requirements.txt`). The only sanctioned divergences in this project: torch+torchvision from the cu126 index (PyPI wheels are ABI-incompatible), and the documented matplotlib add.
2. **torch and torchvision must come from the same cu126 release train and the same patch**: torch 2.14.1+cu126 pairs with torchvision 0.29.1+cu126. A PyPI torchvision (0.29.2) loads with a hard error on first import (`operator torchvision::nms does not exist`). If you upgrade torch, reinstall the matching torchvision in the same command.
3. **Unpinned `pip install X` is a silent no-op when X is already installed.** Verify packages by importing them (and for compiled extensions, importing the ops), never by pip's exit code.
4. **Import pre-flight before every GPU submission**: run `python3 -c "import physics_jepa.train_jepa"` inside the container on a CPU node first. Import failures cost zero on CPU; node-boot + GPU time otherwise.
5. **The cluster's runtime is `singularity`**, not apptainer; the site's sanctioned pattern is `export SINGULARITY_BINDPATH=/home,/scratch,/share/apps` before `singularity exec --nv`. See `scripts/slurm/train_1gpu.sbatch`.
6. **Pip-installed executables live in `/home/$USER/.local/bin`**, which is NOT on the container's default PATH. In sbatch calls, use absolute paths (`/home/$USER/.local/bin/hf`, `/home/$USER/.local/bin/wandb`) or export PATH inside the `bash -c`.
7. **HuggingFace CLI is `hf`** (not `huggingface-cli`) in current versions; the dataset needs no auth token.
8. **Leave the OOD interactive-app "optional slurm options" field EMPTY** — adding cpus/mem overrides there fails submission with "CPU count per node can not be satisfied". Partition n2c48m24, 0 GPUs, 2h works.
9. **The repo is private**: clone with a short-lived classic PAT (repo scope) typed at the password prompt; consider `git config --global credential.helper 'cache --timeout=3600'`.

## Dataset

```bash
# layout produced: $THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}/*.hdf5
# 82 hdf5 trajectory files, ~49 GB; labels (alpha, zeta) in filenames and f['scalars']
```
Downloaded via a CPU sbatch job running the `hf` CLI inside the container
(`/scratch/$USER/download_active_matter.sbatch`). `THE_WELL_DATA_DIR=/scratch/$USER/data_root`,
set automatically in the training sbatch.

## Training

```bash
cd /scratch/$USER/DL-JEPA && git checkout beibarys
sbatch scripts/slurm/train_1gpu.sbatch configs/train_activematter_noanti.yaml          # real run
sbatch scripts/slurm/train_1gpu.sbatch configs/train_activematter_noanti.yaml train.num_epochs=1 train.run_name=smoke-noanti  # smoke
```

Logs: `/scratch/$USER/logs/jepa-<jobid>.out` (created only when the job starts on the node).
Checkpoints: `/scratch/$USER/fall26/checkpoints/<run-dir>/` with `last.pt` resume (atomic write,
`--requeue` handles spot preemption). W&B runs offline (`WANDB_MODE=offline`); sync later with
`/home/$USER/.local/bin/wandb sync` from any wandb directory.

## Known benign warnings

- `Importing from timm.models.layers is deprecated` — the baseline code uses timm's legacy shim;
  it still works; do not "fix" it in the baseline files (diff hygiene).
- A large tensor dumps once at `batch 0` — first-batch debug print in the trainer, not an error.
