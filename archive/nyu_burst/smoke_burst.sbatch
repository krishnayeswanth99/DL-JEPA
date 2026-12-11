#!/usr/bin/env bash
#SBATCH --job-name=active-matter-smoke
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=active-matter-smoke-%j.log

set -euo pipefail

scratch_dir="/scratch/${USER:?}"
project_dir="$scratch_dir/fall26"
repo_dir="$project_dir/physical-representation-learning"
runner="${SLURM_SUBMIT_DIR:?}/smoke_jepa.py"
run_dir="$project_dir/smoke/${SLURM_JOB_ID:?}"
image="${NYU_BURST_IMAGE:-/share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif}"
export THE_WELL_DATA_DIR="$scratch_dir/data"

"${NYU_BURST_APPTAINER:-/share/apps/apptainer/1.5.3/bin/apptainer}" exec --nv --bind "$scratch_dir:$scratch_dir" \
    --overlay "$project_dir/fall26.ext3:ro" "$image" /bin/bash -s -- "$repo_dir" "$runner" "$run_dir" <<'CONTAINER'
set -euo pipefail
cd "$1"
runner="$2"
run_dir="$3"
config="configs/train_activematter_fall26.yaml"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python="/ext3/fall26/bin/python"

if [[ ! -f "$run_dir/step-2.pt" ]]; then
    "$python" -u "$runner" initial "$config" "$run_dir"
fi
if [[ ! -f "$run_dir/step-4.pt" ]]; then
    "$python" -u "$runner" resume "$config" "$run_dir"
fi
"$python" -u "$runner" export "$config" "$run_dir"
printf 'Smoke check complete. Artifacts in %s\n' "$run_dir"
CONTAINER
