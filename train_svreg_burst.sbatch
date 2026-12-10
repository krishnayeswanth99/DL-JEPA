#!/usr/bin/env bash
#SBATCH --job-name=active-matter-svreg
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=active-matter-svreg-%j.log

set -euo pipefail

scratch_dir="/scratch/${USER:?}"
project_dir="$scratch_dir/fall26"
repo_dir="$project_dir/physical-representation-learning"
runner="${SLURM_SUBMIT_DIR:?}/train_svreg.py"
run_dir="${SVREG_RUN_DIR:-$project_dir/svreg/seed-42}"
image="${NYU_BURST_IMAGE:-/share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif}"
export THE_WELL_DATA_DIR="$scratch_dir/data"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$run_dir"
exec 9>"$run_dir/training.lock"
flock -n 9 || { echo "SVReg is already running in $run_dir." >&2; exit 1; }

cd "$repo_dir"
apptainer="${NYU_BURST_APPTAINER:-/share/apps/apptainer/1.5.3/bin/apptainer}"
stop_file="$run_dir/.requeue-$SLURM_JOB_ID"
rm -f "$stop_file"
interrupted=0
trap 'interrupted=1; touch "$stop_file"' USR1

"$apptainer" exec --nv --bind "$scratch_dir:$scratch_dir" \
    --overlay "$project_dir/fall26.ext3:ro" "$image" \
    /ext3/fall26/bin/python -u "$runner" configs/train_activematter_fall26.yaml "$run_dir" \
    --stop-file "$stop_file" "$@" &
worker=$!

# A trapped signal can interrupt wait while the worker saves its checkpoint.
while true; do
    interrupted=0
    status=0
    wait "$worker" || status=$?
    [[ "$interrupted" -eq 1 ]] || break
done
if [[ "$status" -eq 75 ]]; then
    echo "SVReg checkpoint saved. Submitting a continuation for job $SLURM_JOB_ID."
    flock -u 9
    cd "$SLURM_SUBMIT_DIR"
    sbatch --dependency=afterok:"$SLURM_JOB_ID" train_svreg_burst.sbatch "$@"
    exit 0
fi
exit "$status"
