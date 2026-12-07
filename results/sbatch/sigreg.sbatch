#!/bin/bash
#SBATCH --job-name=sigreg
#SBATCH --partition=c12m85-a100-1
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/logs/%x-%j.out

export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
singularity exec --nv --overlay /scratch/$USER/overlay-jepa.ext3:ro \
  /share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif /bin/bash -c "
  cd /scratch/$USER/DL-JEPA
  export THE_WELL_DATA_DIR=/scratch/$USER/data_root
  export WANDB_MODE=offline
  python3 -m physics_jepa.train_jepa configs/train_activematter_sigreg.yaml $*
"
