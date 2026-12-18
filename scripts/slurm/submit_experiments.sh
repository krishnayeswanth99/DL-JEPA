#!/usr/bin/env bash
# Submit the experiment runs as separate A100 jobs so they train in parallel.
#   bash scripts/slurm/submit_experiments.sh            # E, F, G, H (v2 + flip set)
#   bash scripts/slurm/submit_experiments.sh exp_a_slow64 exp_d_slow64_flip05
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p "/scratch/$USER/logs"
experiments=("$@")
[[ ${#experiments[@]} -gt 0 ]] || experiments=(exp_e_v2_flip05 exp_f_v2_flip10 exp_g_v2_flip05_lag48 exp_h_v2_flip05_symbt)
for name in "${experiments[@]}"; do
    [[ -f "configs/train_activematter_$name.yaml" ]] || { echo "no config for $name" >&2; exit 1; }
    sbatch --job-name="$name" scripts/slurm/exp_1gpu.sbatch "$name"
done
squeue -u "$USER"
