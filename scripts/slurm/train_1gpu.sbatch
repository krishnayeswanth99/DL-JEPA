#!/bin/bash
#SBATCH --job-name=jepa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out
##SBATCH --account=REPLACE_ONCE_ANNOUNCED

# Submit from the repo root:
#   sbatch scripts/slurm/train_1gpu.sbatch <config.yaml> [hydra overrides...]
# e.g.
#   sbatch scripts/slurm/train_1gpu.sbatch configs/train_activematter_fall26.yaml train.run_name=vicreg
# If preempted, Slurm requeues the job and training resumes from <out_path>/<run_name>/last.pt.
# Slurm needs the log folder before submit: mkdir -p /scratch/$USER/logs
CONFIG=${1:?usage: sbatch train_1gpu.sbatch <config.yaml> [overrides...]}
shift

# EDIT these two paths to match the environment you built.
OVERLAY=/scratch/$USER/overlay-jepa.ext3:ro
SIF=/share/apps/images/REPLACE_WITH_CUDA_IMAGE.sif

echo "job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"

apptainer exec --nv --overlay $OVERLAY $SIF /bin/bash -c "
  source /ext3/env.sh
  export THE_WELL_DATA_DIR=/scratch/$USER/data
  export WANDB_MODE=\${WANDB_MODE:-offline}
  python -m physics_jepa.train_jepa $CONFIG $*
"
