#!/bin/bash
#SBATCH --job-name=sigreg_v6
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out

# Train the SIGReg baseline arm (provided code: sim 2 + bcs 1 on the
# gaussian_matching path, std/cov inert) with the ishan v6 encoder, the
# brief section 4 fairness retrain, then run the official extraction and
# score.py so the job ends with its receipts:
#   sbatch results/sbatch/sigreg_v6.sbatch
# Submit from the repo root (the sigreg-v6-encoder branch checkout).
# Outputs: checkpoints under <out_path>/active_matter-4frames-cnn-jepa-sigreg_v6_<date>,
# receipts under /scratch/$USER/fall26/sigreg_v6/eval/{validation.txt,test.txt,sigreg_v6.npz}.
# Requeue note: this fork writes per-epoch ConvEncoder_<N>.pth with no last.pt,
# so a requeued job restarts training from epoch 0 into a fresh dated directory.

set -uo pipefail
export USER=${USER:-$(whoami)}
REPO=${SLURM_SUBMIT_DIR:?submit from the repo root}
NAME=sigreg_v6
RUN_ROOT=${SIGREG_V6_RUN_ROOT:-/scratch/$USER/fall26/$NAME}
DATA_ROOT=${THE_WELL_DATA_DIR:-}
if [[ -z "$DATA_ROOT" ]]; then
    for candidate in /scratch/$USER/data_root /scratch/$USER/data; do
        [[ -d "$candidate/active_matter" ]] && { DATA_ROOT=$candidate; break; }
    done
fi
DATA_ROOT=${DATA_ROOT:-/scratch/$USER/data}
[[ -d "$DATA_ROOT/active_matter" ]] || { echo "No dataset at $DATA_ROOT/active_matter; set THE_WELL_DATA_DIR" >&2; exit 1; }

if [[ -z "${OVERLAY:-}" ]]; then
    for candidate in /scratch/$USER/overlay-jepa.ext3 /scratch/$USER/envs/jepa.ext3 /scratch/$USER/fall26/fall26.ext3 \
                     $(find /scratch/$USER -maxdepth 3 -name '*.ext3' 2>/dev/null); do
        [[ -f "$candidate" ]] && { OVERLAY=$candidate; break; }
    done
fi
[[ -n "${OVERLAY:-}" ]] || { echo "No .ext3 overlay found under /scratch/$USER; set OVERLAY" >&2; exit 1; }
OVERLAY=${OVERLAY%:ro}
if [[ -z "${SIF:-}" ]]; then
    for candidate in /share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif \
                     /share/apps/images/cuda12.6.3-cudnn9.5.1-devel-ubuntu22.04.5.sif \
                     /share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif \
                     /share/apps/images/cuda12*-ubuntu*.sif; do
        [[ -f "$candidate" ]] && { SIF=$candidate; break; }
    done
fi
[[ -n "${SIF:-}" && -f "$SIF" ]] || { echo "No container image found; set SIF" >&2; exit 1; }
CONTAINER=$(command -v singularity || command -v apptainer || echo /share/apps/apptainer/1.5.3/bin/apptainer)
[[ -x "$CONTAINER" ]] || { echo "No container runtime found at $CONTAINER" >&2; exit 1; }

echo "job $SLURM_JOB_ID ($NAME), restart ${SLURM_RESTART_COUNT:-0}, on $(hostname)"
echo "overlay $OVERLAY, image $SIF, data $DATA_ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export SINGULARITY_CACHEDIR=/scratch/$USER/.singularity/cache
export SINGULARITY_TMPDIR=/scratch/$USER/.singularity/tmp
export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
# exported so the inner container shell below can see it
export RUN_ROOT
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$RUN_ROOT"

"$CONTAINER" exec --nv --bind /scratch/$USER --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  if [ -f /ext3/env.sh ]; then source /ext3/env.sh
  elif [ -x /ext3/fall26/bin/python3 ]; then export PATH=/ext3/fall26/bin:\$PATH
  elif [ -x /ext3/miniforge3/bin/python3 ]; then export PATH=/ext3/miniforge3/bin:\$PATH
  elif [ -x /ext3/miniconda3/bin/python3 ]; then export PATH=/ext3/miniconda3/bin:\$PATH
  else export PATH=/home/$USER/.local/bin:\$PATH
  fi
  python3 -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())'
  export THE_WELL_DATA_DIR=$DATA_ROOT
  export WANDB_MODE=offline
  export WANDB_DIR=$RUN_ROOT
  cd $REPO
  python3 -m physics_jepa.train_jepa configs/train_activematter_sigreg_v6.yaml
  # train.py creates the run directory as <out_path>/<run_name>_<date> with a
  # timestamped suffix, so resolve the newest match rather than the bare name
  # (a requeue restart creates a fresh dated directory and trains into that one)
  OUTBASE=\$(python3 -c 'import os; from physics_jepa.utils.hydra import compose; c = compose(\"configs/train_activematter_sigreg_v6.yaml\"); print(c.out_path)')
  RUN=\$(python3 -c 'from physics_jepa.utils.hydra import compose; c = compose(\"configs/train_activematter_sigreg_v6.yaml\"); print(f\"{c.dataset.name}-{c.dataset.num_frames}frames-{c.model.name}-{c.model.objective}-{c.train.run_name}\")')
  CKPT=\$(ls -dt \"\$OUTBASE/\$RUN\"_* 2>/dev/null | head -1)
  [[ -n \"\$CKPT\" && -d \"\$CKPT\" ]] || { echo \"checkpoint dir \$OUTBASE/\$RUN_* not found\" >&2; exit 1; }
  EVAL=\$RUN_ROOT/eval
  mkdir -p \"\$EVAL\"
  python3 scripts/eval/eval_probe.py extract --repo $REPO \
    --config configs/train_activematter_sigreg_v6.yaml --ckpt-dir \"\$CKPT\" \
    --data-dir $DATA_ROOT/active_matter --out \"\$EVAL\" --score-npz \"\$EVAL/$NAME.npz\" --batch-size 8
  python3 scripts/eval/eval_probe.py probe --features \"\$EVAL\"
  python3 score.py --data $DATA_ROOT/active_matter \"\$EVAL/$NAME.npz\" | tee \"\$EVAL/validation.txt\"
  python3 score.py --test --data $DATA_ROOT/active_matter \"\$EVAL/$NAME.npz\" | tee \"\$EVAL/test.txt\"
  echo SIGREG_V6 ALL DONE
"
