#!/bin/bash
#SBATCH --job-name=score
#SBATCH --partition=c12m85-a100-1
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/logs/%x-%j.out

CFG=${3:-configs/train_activematter_sigreg.yaml}
CKPT=${1:?usage: sbatch score.sbatch <ConvEncoder_N.pth> <label>}
NAME=${2:?give a label, e.g. sigreg_ep29}
export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
singularity exec --nv --overlay /scratch/$USER/overlay-jepa.ext3:ro \
  /share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif /bin/bash -c "
  cd /scratch/$USER/DL-JEPA
  export THE_WELL_DATA_DIR=/scratch/$USER/data_root
  PYTHONPATH=. python3 scripts/active_matter/export_embeddings.py --config $CFG --ckpt $CKPT --out /scratch/$USER/$NAME.npz
  python3 score.py /scratch/$USER/$NAME.npz --test
"
