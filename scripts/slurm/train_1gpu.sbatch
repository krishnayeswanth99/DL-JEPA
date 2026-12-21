#!/bin/bash
#SBATCH --job-name=jepa
#SBATCH --partition=c12m85-a100-1
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out

# Submit from the repo root:
#   sbatch scripts/slurm/train_1gpu.sbatch <config.yaml> [hydra overrides...]
# e.g.
#   sbatch scripts/slurm/train_1gpu.sbatch configs/train_activematter_noanti.yaml
# Smoke test:
#   sbatch scripts/slurm/train_1gpu.sbatch configs/train_activematter_noanti.yaml train.num_epochs=1 train.run_name=smoke-noanti
# If preempted, Slurm requeues the job and training resumes from <out_path>/<run_name>/last.pt.
# Slurm needs the log folder before submit: mkdir -p /scratch/$USER/logs
CONFIG=${1:?usage: sbatch train_1gpu.sbatch <config.yaml> [overrides...]}
shift

# Environment built 2026-12-03 (see docs/): torch 2.14.1+cu126 pip-installed
# into the user site through this overlay. Cluster uses singularity (v3 name).
export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
# Concurrent jobs cannot share one read-write overlay (exclusive lock).
# Set OVERLAY_OVERRIDE in the submitting shell to point at a per-job copy.
OVERLAY=${OVERLAY_OVERRIDE:-/scratch/$USER/overlay-jepa.ext3}
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif

echo "job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"

singularity exec --nv --overlay $OVERLAY $SIF /bin/bash -c "
  cd /scratch/$USER/DL-JEPA
  export THE_WELL_DATA_DIR=/scratch/$USER/data_root
  export WANDB_MODE=\${WANDB_MODE:-offline}
  python3 -m physics_jepa.train_jepa $CONFIG $*
"
