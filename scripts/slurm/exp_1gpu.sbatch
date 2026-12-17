#!/bin/bash
#SBATCH --job-name=jepa-exp
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out

# Train one experiment, then run the probes and score.py (val and test) on it.
#   sbatch --job-name=exp_a scripts/slurm/exp_1gpu.sbatch exp_a_slow64
# Submit from the repo root. A requeued job resumes from <run>/checkpoints/.../last.pt,
# and evaluation runs only after training reaches its last epoch.
# Outputs: /scratch/$USER/fall26/exp/<name>/{train.log,checkpoints,eval/validation.txt,eval/test.txt}
NAME=${1:?usage: sbatch scripts/slurm/exp_1gpu.sbatch <experiment name>}
export USER=${USER:-$(whoami)}

OVERLAY=${OVERLAY:-/scratch/$USER/envs/jepa.ext3:ro}
SIF=${SIF:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
REPO=${SLURM_SUBMIT_DIR:?}
RUN_ROOT=/scratch/$USER/fall26/exp/$NAME

echo "job $SLURM_JOB_ID ($NAME), restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export SINGULARITY_CACHEDIR=/scratch/$USER/.singularity/cache
export SINGULARITY_TMPDIR=/scratch/$USER/.singularity/tmp
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$RUN_ROOT"

singularity exec --nv --bind /scratch/$USER --overlay "$OVERLAY" "$SIF" /bin/bash -c "
  set -euo pipefail
  source /ext3/env.sh
  export THE_WELL_DATA_DIR=/scratch/$USER/data
  export ISHAN_RUN_ROOT=$RUN_ROOT
  export WANDB_MODE=\${WANDB_MODE:-offline}
  cd $REPO
  bash scripts/run_ishan.sh $NAME train
  bash scripts/run_ishan.sh $NAME evaluate
"
