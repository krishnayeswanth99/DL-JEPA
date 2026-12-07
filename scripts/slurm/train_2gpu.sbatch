#!/bin/bash
#SBATCH --job-name=jepa2
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=20
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out

# Two-GPU training: torchrun sets LOCAL_RANK on each rank; the stock
# Trainer picks that up, initializes NCCL, wraps the components in DDP
# sharding the batch across ranks, and holds the global batch at 256 by
# halving the gradient-accumulation steps automatically.
#
# Submit from the repo root:
#   sbatch scripts/slurm/train_2gpu.sbatch <config.yaml> [hydra overrides...]
# First use should be a smoke: 20-30 steps (train.num_epochs left at 5 works
# as the first cell screen; a quicker check is train.val_steps=2 on a short
# run, killed manually after ~5 min). Watch: both GPUs busy in nvidia-smi
# through the validation pass, loss components sane, checkpoints written.
CONFIG=${1:?usage: sbatch train_2gpu.sbatch <config.yaml> [overrides...]}
shift
# USER can arrive empty in batch shells; fall back to whoami.
export USER=${USER:-$(whoami)}

OVERLAY=/scratch/$USER/envs/jepa.ext3:ro
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif

echo "job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

export SINGULARITY_CACHEDIR=/scratch/$USER/.singularity/cache
export SINGULARITY_TMPDIR=/scratch/$USER/.singularity/tmp
mkdir -p $SINGULARITY_CACHEDIR $SINGULARITY_TMPDIR /tmp/singularity-cache-$USER
mkdir -p /scratch/$USER/logs /scratch/$USER/fall26/checkpoints

singularity exec --nv --bind /scratch/$USER --overlay $OVERLAY $SIF /bin/bash -c "
  source /ext3/env.sh
  export THE_WELL_DATA_DIR=/scratch/$USER/data
  export WANDB_MODE=\${WANDB_MODE:-offline}
  export MASTER_ADDR=localhost
  export MASTER_PORT=\${MASTER_PORT:-29500}
  torchrun --nnodes=1 --nproc_per_node=2 -m physics_jepa.train_jepa $CONFIG $*
"
