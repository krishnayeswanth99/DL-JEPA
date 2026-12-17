#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash scripts/run_ishan.sh {ishan_v2|ishan_v3|ishan_v4|exp_a_slow64|exp_b_slow64_floor64|exp_c_slow96|exp_d_slow64_flip05} {train|evaluate}\n'
}

case "${1:-}" in
    ishan_v2|ishan_v3|ishan_v4|exp_a_slow64|exp_b_slow64_floor64|exp_c_slow96|exp_d_slow64_flip05) version="$1" ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
case "${2:-}" in
    train|evaluate) action="$2" ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ISHAN_RUN_ROOT="${ISHAN_RUN_ROOT:-$repo_root/runs/$version}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-$ISHAN_RUN_ROOT}"
data_dir="${THE_WELL_DATA_DIR:?Set THE_WELL_DATA_DIR to the directory containing active_matter}/active_matter"
data_dir="$(cd "$data_dir" && pwd)"
export THE_WELL_DATA_DIR="$(dirname "$data_dir")"

config="$repo_root/configs/train_activematter_$version.yaml"
checkpoint_dir="$ISHAN_RUN_ROOT/checkpoints/active_matter-4frames-cnn-jepa-$version"
eval_dir="$ISHAN_RUN_ROOT/eval"
score_input="$eval_dir/$version.npz"

cd "$repo_root"
mkdir -p "$ISHAN_RUN_ROOT" "$WANDB_DIR"

case "$action" in
    train)
        python -u -m physics_jepa.train_jepa "$config" \
            'out_path=${oc.env:ISHAN_RUN_ROOT}/checkpoints' \
            'cache_path=${oc.env:ISHAN_RUN_ROOT}/cache' \
            2>&1 | tee -a "$ISHAN_RUN_ROOT/train.log"
        ;;
    evaluate)
        python -u scripts/eval/eval_probe.py extract --repo "$repo_root" \
            --config "$config" --ckpt-dir "$checkpoint_dir" --data-dir "$data_dir" \
            --out "$eval_dir" --score-npz "$score_input"
        python -u scripts/eval/eval_probe.py probe --features "$eval_dir"
        python score.py --data "$data_dir" "$score_input" | tee "$eval_dir/validation.txt"
        python score.py --test --data "$data_dir" "$score_input" | tee "$eval_dir/test.txt"
        ;;
esac
