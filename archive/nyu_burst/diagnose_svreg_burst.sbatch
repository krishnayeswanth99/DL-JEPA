#!/usr/bin/env bash
#SBATCH --job-name=svreg-collapse-check
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=svreg-collapse-%j.log

set -euo pipefail

scratch_dir="/scratch/${USER:?}"
project_dir="$scratch_dir/fall26"
repo_dir="$project_dir/physical-representation-learning"
runner="${SLURM_SUBMIT_DIR:?}/diagnose_svreg.py"
run_dir="$project_dir/svreg/seed-42"
image="${NYU_BURST_IMAGE:-/share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif}"
export THE_WELL_DATA_DIR="$scratch_dir/data"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=2
container_options=()
if [[ -n "${SLURM_JOB_GPUS:-}" ]]; then
    container_options+=(--nv)
    device=cuda
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
else
    device=cpu
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
fi

cd "$repo_dir"
"${NYU_BURST_APPTAINER:-/share/apps/apptainer/1.5.3/bin/apptainer}" exec "${container_options[@]}" \
    --bind "$scratch_dir:$scratch_dir" --overlay "$project_dir/fall26.ext3:ro" "$image" \
    /ext3/fall26/bin/python -u "$runner" "$run_dir" --device "$device" "$@"
