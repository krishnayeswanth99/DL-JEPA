#!/bin/bash
#SBATCH --job-name=jepa
#SBATCH --account=REPLACE_WITH_YOUR_ACCOUNT
#SBATCH --partition=c12m85-a100-1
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
#   sbatch scripts/slurm/train_1gpu.sbatch configs/train_activematter_fall26.yaml train.run_name=vicreg
# If preempted, Slurm requeues the job and training resumes from <out_path>/<run_name>/last.pt.
# Slurm needs the log folder before submit: mkdir -p /scratch/$USER/logs
# Find your account with: sacctmgr -nP show assoc user=$USER format=account,partition
CONFIG=${1:?usage: sbatch train_1gpu.sbatch <config.yaml> [overrides...]}
shift
export USER=${USER:-$(whoami)}   # can be empty in batch shells

# Paths from CLUSTER_SETUP.md. Change them if you used other names.
OVERLAY=/scratch/$USER/envs/jepa.ext3:ro
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif

echo "job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Singularity needs temp/cache dirs that exist on this node.
export SINGULARITY_CACHEDIR=/scratch/$USER/.singularity/cache
export SINGULARITY_TMPDIR=/scratch/$USER/.singularity/tmp
mkdir -p $SINGULARITY_CACHEDIR $SINGULARITY_TMPDIR /tmp/singularity-cache-$USER
mkdir -p /scratch/$USER/fall26/checkpoints   # out_path in the config

# /scratch is not mounted in the container by default on burst nodes.
singularity exec --nv --bind /scratch/$USER --overlay $OVERLAY $SIF /bin/bash -c "
  source /ext3/env.sh
  export THE_WELL_DATA_DIR=/scratch/$USER/data
  export WANDB_MODE=\${WANDB_MODE:-offline}
  python -m physics_jepa.train_jepa $CONFIG $*
"
