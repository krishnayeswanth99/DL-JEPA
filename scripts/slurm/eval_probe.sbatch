#!/bin/bash
#SBATCH --job-name=jepa-eval
#SBATCH --account=REPLACE_WITH_YOUR_ACCOUNT
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out

# Frozen-encoder eval (linear probe + kNN on alpha/zeta) for one training run.
#
#   sbatch eval_probe.sbatch [RUN_NAME] [extra args for "eval_probe.py extract"...]
# e.g.
#   sbatch eval_probe.sbatch vicreg
#   sbatch eval_probe.sbatch vicreg --epoch 19          # a specific ConvEncoder_<epoch>.pth
#
# RUN_NAME is the train.run_name of the run (default vicreg); the checkpoint dir is
#   /scratch/$USER/fall26/checkpoints/active_matter-4frames-cnn-jepa-$RUN_NAME
# and results go to
#   /scratch/$USER/fall26/eval/active_matter-4frames-cnn-jepa-$RUN_NAME/results.json
# Set CKPT_DIR=... in the environment to point at any other run dir instead.
#
# Before the first submit: mkdir -p /scratch/$USER/logs
# Use the same --account you used for the training job.
RUN_NAME=${1:-vicreg}
shift || true
export USER=${USER:-$(whoami)}   # can be empty in batch shells

# Paths (same as scripts/slurm/train_1gpu.sbatch). Change them if yours differ.
OVERLAY=/scratch/$USER/envs/jepa.ext3:ro
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
REPO=/scratch/$USER/DL-JEPA                       # team repo (for physics_jepa + training config)
EVAL_SCRIPT=/scratch/$USER/eval/eval_probe.py     # where you copied eval_probe.py
CONFIG=${CONFIG:-$REPO/configs/train_activematter_fall26.yaml}   # used only if the run dir has no config.yaml
CKPT_DIR=${CKPT_DIR:-/scratch/$USER/fall26/checkpoints/active_matter-4frames-cnn-jepa-$RUN_NAME}
OUT=/scratch/$USER/fall26/eval/$(basename "$CKPT_DIR")

echo "job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "ckpt dir: $CKPT_DIR"; ls -l "$CKPT_DIR" || { echo "checkpoint dir not found"; exit 1; }

export SINGULARITY_CACHEDIR=/scratch/$USER/.singularity/cache
export SINGULARITY_TMPDIR=/scratch/$USER/.singularity/tmp
mkdir -p $SINGULARITY_CACHEDIR $SINGULARITY_TMPDIR /tmp/singularity-cache-$USER "$OUT"

# Config: the run dir's config.yaml if train.py wrote one, else the training yaml.
CONFIG_ARG=""
[ -f "$CKPT_DIR/config.yaml" ] || CONFIG_ARG="--config $CONFIG"

singularity exec --nv --bind /scratch/$USER --overlay $OVERLAY $SIF /bin/bash -c "
  set -e
  source /ext3/env.sh
  export THE_WELL_DATA_DIR=/scratch/$USER/data
  export PHYSICS_JEPA_REPO=$REPO
  cd $REPO
  # 1) embeddings (skipped on requeue if a previous attempt finished them)
  if [ -f $OUT/train.npz ] && [ -f $OUT/val.npz ] && [ -f $OUT/test.npz ] && [ -f $OUT/meta.json ]; then
    echo 'features already extracted, skipping extract'
  else
    python $EVAL_SCRIPT extract --repo $REPO --ckpt-dir $CKPT_DIR $CONFIG_ARG \
        --data-dir /scratch/$USER/data/active_matter --out $OUT \
        --batch-size 64 --num-workers 8 --seed 42 $*
  fi
  # 2) linear probe + kNN (val picks hyperparameters, test scored once)
  python $EVAL_SCRIPT probe --features $OUT --seed 42
"
echo "results: $OUT/results.json"
