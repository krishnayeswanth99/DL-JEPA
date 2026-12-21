#!/bin/bash
#SBATCH --job-name=score_spp
#SBATCH --partition=c12m85-a100-1
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/logs/%x-%j.out

C=/scratch/$USER/fall26/checkpoints
VC=$C/$(ls $C | grep sigreg-poolvc-seed42)/ConvEncoder_29.pth
SG=$C/$(ls $C | grep sigreg-bcs20-seed42)/ConvEncoder_29.pth
export SINGULARITY_BINDPATH=/home,/scratch,/share/apps
singularity exec --nv --overlay /scratch/$USER/overlay-jepa.ext3:ro \
  /share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif /bin/bash -c "
  cd /scratch/$USER/DL-JEPA
  export THE_WELL_DATA_DIR=/scratch/$USER/data_root
  E='python3 scripts/active_matter/export_embeddings.py --config configs/train_activematter_sigreg.yaml --grid 1 2'
  PYTHONPATH=. \$E --ckpt $VC --out /scratch/$USER/poolvc_spp.npz
  PYTHONPATH=. \$E --ckpt $SG --out /scratch/$USER/sigreg_spp.npz
  PYTHONPATH=. \$E --out /scratch/$USER/random_spp.npz
  python3 score.py /scratch/$USER/poolvc_spp.npz /scratch/$USER/sigreg_spp.npz /scratch/$USER/random_spp.npz --test
"
