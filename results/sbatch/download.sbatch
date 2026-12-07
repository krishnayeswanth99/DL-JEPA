#!/bin/bash
#SBATCH --job-name=download
#SBATCH --partition=n2c48m24
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/logs/%x-%j.out

export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
singularity exec --overlay /scratch/$USER/overlay-jepa.ext3 \
  /share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif /bin/bash -c "
  /home/$USER/.local/bin/hf download polymathic-ai/active_matter --repo-type dataset \
    --local-dir /scratch/$USER/data_root/active_matter
"
