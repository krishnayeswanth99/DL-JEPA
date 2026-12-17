#!/usr/bin/env bash
# Submit the experiment runs as separate A100 jobs so they train in parallel.
#   bash scripts/slurm/submit_experiments.sh            # A, B, C, D
#   bash scripts/slurm/submit_experiments.sh exp_a_slow64 exp_d_slow64_flip05
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p "/scratch/$USER/logs"
experiments=("$@")
[[ ${#experiments[@]} -gt 0 ]] || experiments=(exp_a_slow64 exp_b_slow64_floor64 exp_c_slow96 exp_d_slow64_flip05)
for name in "${experiments[@]}"; do
    [[ -f "configs/train_activematter_$name.yaml" ]] || { echo "no config for $name" >&2; exit 1; }
    sbatch --job-name="$name" scripts/slurm/exp_1gpu.sbatch "$name"
done
squeue -u "$USER"
