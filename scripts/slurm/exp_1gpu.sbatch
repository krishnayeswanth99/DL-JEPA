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
# Evaluate only (no training): EVAL_ONLY=1 sbatch --job-name=eval_a scripts/slurm/exp_1gpu.sbatch exp_a_slow64
# Finds the env overlay, image and data itself; override with OVERLAY=..., SIF=..., THE_WELL_DATA_DIR=...,
# and ENV_SETUP='source /ext3/...' if the overlay's Python is activated some other way.
# Outputs: /scratch/$USER/fall26/exp/<name>/{train.log,checkpoints,eval/validation.txt,eval/test.txt}
NAME=${1:?usage: sbatch scripts/slurm/exp_1gpu.sbatch <experiment name>}
export USER=${USER:-$(whoami)}

REPO=${SLURM_SUBMIT_DIR:?}
RUN_ROOT=${ISHAN_RUN_ROOT:-/scratch/$USER/fall26/exp/$NAME}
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

echo "job $SLURM_JOB_ID ($NAME), restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"
echo "overlay $OVERLAY, image $SIF, data $DATA_ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export SINGULARITY_CACHEDIR=/scratch/$USER/.singularity/cache
export SINGULARITY_TMPDIR=/scratch/$USER/.singularity/tmp
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$RUN_ROOT"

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
  export THE_WELL_DATA_DIR=$DATA_ROOT
  export ISHAN_RUN_ROOT=$RUN_ROOT
  export WANDB_MODE=\${WANDB_MODE:-offline}
  cd $REPO
  # EVAL_ONLY=1 skips training and evaluates the saved checkpoints (e.g. after a failed evaluate step).
  if [ \"${EVAL_ONLY:-0}\" != 1 ]; then bash scripts/run_ishan.sh $NAME train; fi
  bash scripts/run_ishan.sh $NAME evaluate
"
