#!/bin/bash
#SBATCH --job-name=jepa-repool
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out

# Re-extract a trained encoder's features with another parameter-free pooling and score them on VAL only.
#   sbatch --job-name=repool_a scripts/slurm/repool.sbatch exp_a_slow64 mean_std
# Submit from the repo root. Pooling: mean (128-d, what we submit) or mean_std (256-d: spatial mean and std).
# The checkpoint and config default to an experiment run by exp_1gpu.sbatch; for other runs
# (the baselines) set CKPT_DIR=/path/to/checkpoint/dir and CONFIG=configs/<training config>.yaml.
# Output: /scratch/$USER/fall26/repool/<name>-<pooling>/{<name>-<pooling>.npz,validation.txt}
# Test is not scored here; run score.py --test on the npz only for the setting you finally choose.
NAME=${1:?usage: sbatch scripts/slurm/repool.sbatch <run name> [mean|mean_std]}
POOL=${2:-mean_std}
export USER=${USER:-$(whoami)}

REPO=${SLURM_SUBMIT_DIR:?}
CKPT_DIR=${CKPT_DIR:-/scratch/$USER/fall26/exp/$NAME/checkpoints/active_matter-4frames-cnn-jepa-$NAME}
CONFIG=${CONFIG:-configs/train_activematter_$NAME.yaml}
OUT=/scratch/$USER/fall26/repool/$NAME-$POOL
DATA_ROOT=${THE_WELL_DATA_DIR:-}
if [[ -z "$DATA_ROOT" ]]; then
    for candidate in /scratch/$USER/data_root /scratch/$USER/data; do
        [[ -d "$candidate/active_matter" ]] && { DATA_ROOT=$candidate; break; }
    done
fi
DATA_ROOT=${DATA_ROOT:-/scratch/$USER/data}

# Environment overlay: $OVERLAY if set, else the first one found in the usual places.
if [[ -z "${OVERLAY:-}" ]]; then
    for candidate in /scratch/$USER/overlay-jepa.ext3 /scratch/$USER/envs/jepa.ext3 /scratch/$USER/fall26/fall26.ext3 \
                     $(find /scratch/$USER -maxdepth 3 -name '*.ext3' 2>/dev/null); do
        [[ -f "$candidate" ]] && { OVERLAY=$candidate; break; }
    done
fi
[[ -n "${OVERLAY:-}" ]] || { echo "No .ext3 overlay found under /scratch/$USER; set OVERLAY=/path/to/env.ext3" >&2; exit 1; }
OVERLAY=${OVERLAY%:ro}
# Container image: $SIF if set, else the first image that exists.
if [[ -z "${SIF:-}" ]]; then
    for candidate in /share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif \
                     /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
                     /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif \
                     /share/apps/images/cuda-12*-ubuntu*.sif /share/apps/images/cuda12*-ubuntu*.sif; do
        [[ -f "$candidate" ]] && { SIF=$candidate; break; }
    done
fi
[[ -n "${SIF:-}" && -f "$SIF" ]] || { echo "No container image found; set SIF=/path/to/image.sif" >&2; exit 1; }
CONTAINER=$(command -v singularity || command -v apptainer || echo /share/apps/apptainer/1.5.3/bin/apptainer)
[[ -d "$DATA_ROOT/active_matter" ]] || { echo "No dataset at $DATA_ROOT/active_matter; set THE_WELL_DATA_DIR" >&2; exit 1; }

[[ -d "$CKPT_DIR" ]] || { echo "No checkpoint dir $CKPT_DIR; set CKPT_DIR" >&2; exit 1; }
[[ -f "$REPO/$CONFIG" || -f "$CONFIG" ]] || { echo "No config $CONFIG; set CONFIG" >&2; exit 1; }

echo "job $SLURM_JOB_ID (repool $NAME, $POOL), on $(hostname)"
echo "checkpoint $CKPT_DIR, config $CONFIG, overlay $OVERLAY, image $SIF, data $DATA_ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export SINGULARITY_CACHEDIR=/scratch/$USER/.singularity/cache
export SINGULARITY_TMPDIR=/scratch/$USER/.singularity/tmp
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$OUT"
RUN_ROOT=$OUT   # the python3 fallback below puts its link here

"$CONTAINER" exec --nv --bind /scratch/$USER --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  # Activate whichever Python environment the overlay holds.
  if [ -n \"${ENV_SETUP:-}\" ]; then ${ENV_SETUP:-:}
  elif [ -f /ext3/env.sh ]; then source /ext3/env.sh
  elif [ -x /ext3/fall26/bin/python ]; then export PATH=/ext3/fall26/bin:\$PATH
  elif [ -x /ext3/miniforge3/bin/python ]; then export PATH=/ext3/miniforge3/bin:\$PATH
  elif [ -x /ext3/miniconda3/bin/python ]; then export PATH=/ext3/miniconda3/bin:\$PATH
  fi
  # Images such as Ubuntu 24.04 ship only python3; run_ishan.sh and score.py call python.
  if ! command -v python >/dev/null; then
    mkdir -p $RUN_ROOT/bin && ln -sf \"\$(command -v python3)\" $RUN_ROOT/bin/python
    export PATH=$RUN_ROOT/bin:\$PATH
  fi
  echo \"python: \$(command -v python)\"
  python -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())'
  cd $REPO
  python -u scripts/eval/eval_probe.py extract --repo $REPO --config $CONFIG --ckpt-dir $CKPT_DIR \\
      --data-dir $DATA_ROOT/active_matter --out $OUT --score-npz $OUT/$NAME-$POOL.npz \\
      --pooling $POOL --batch-size 64 --num-workers 8
  python score.py --data $DATA_ROOT/active_matter $OUT/$NAME-$POOL.npz | tee $OUT/validation.txt
"
