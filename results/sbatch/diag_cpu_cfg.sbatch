#!/bin/bash
#SBATCH --job-name=diag_cpu
#SBATCH --partition=n2c48m24
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/logs/%x-%j.out

CFG=${3:-configs/train_activematter_sigreg.yaml}
CKPT=${1:?usage: sbatch diag.sbatch <ConvEncoder_N.pth|none>}
CKPT_ARG=""; [ "$CKPT" != "none" ] && CKPT_ARG="--ckpt $CKPT"
export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
singularity exec --overlay /scratch/$USER/overlay-jepa.ext3:ro \
  /share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif /bin/bash -c "
  cd /scratch/$USER/DL-JEPA
  export THE_WELL_DATA_DIR=/scratch/$USER/data_root
  PYTHONPATH=. python3 scripts/active_matter/token_rank.py --config $CFG $CKPT_ARG
"
