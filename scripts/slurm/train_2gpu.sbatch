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

# Two-GPU training with the ENV.md-verified environment (same overlay and
# image as train_1gpu.sbatch; torch 2.14.1+cu126 in the user overlay).
# torchrun sets LOCAL_RANK per rank; the Trainer initializes NCCL, wraps the
# components in DDP, and holds the global batch at 256 by halving the
# gradient-accumulation steps automatically (batch 32 x 2 GPUs x 4 steps).
#
# Submit from the repo root:
#   sbatch scripts/slurm/train_2gpu.sbatch <config.yaml> [hydra overrides...]
# Watch the first minutes for: two GPUs in the nvidia-smi header, a
# "2 devices" line from the trainer, grad accumulation 4, and nonzero
# sacreg by window step 2 (n_rows past 129).
CONFIG=${1:?usage: sbatch train_2gpu.sbatch <config.yaml> [overrides...]}
shift
# USER can arrive empty in batch shells; fall back to whoami.
export USER=${USER:-$(whoami)}

# Environment paths from ENV.md / train_1gpu.sbatch (job 55941 ran on these).
export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
OVERLAY=/scratch/$USER/overlay-jepa.ext3
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif

echo "job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

mkdir -p /scratch/$USER/logs /scratch/$USER/fall26/checkpoints

singularity exec --nv --overlay $OVERLAY $SIF /bin/bash -c "
  cd /scratch/$USER/DL-JEPA
  export THE_WELL_DATA_DIR=/scratch/$USER/data_root
  export WANDB_MODE=\${WANDB_MODE:-offline}
  export MASTER_ADDR=localhost
  export MASTER_PORT=\${MASTER_PORT:-29500}
  torchrun --nnodes=1 --nproc_per_node=2 -m physics_jepa.train_jepa $CONFIG $*
"
