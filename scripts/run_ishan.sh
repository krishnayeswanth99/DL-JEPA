#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash scripts/run_ishan.sh VERSION {train|evaluate}\n'
    printf 'Versions: ishan_v2 through ishan_v8, exp_a_slow64, exp_b_slow64_floor64, exp_c_slow96, exp_d_slow64_flip05, exp_e..exp_j,\n'
    printf '          vicreg_v6, noanti_v6 (the v6-encoder baseline retrains)\n'
    printf 'Set ISHAN_NUM_EPOCHS to override the training budget. Set ISHAN_VALIDATION_ONLY=1 for a screening run.\n'
}

case "${1:-}" in
    ishan_v[2-8]|exp_a_slow64|exp_b_slow64_floor64|exp_c_slow96|exp_d_slow64_flip05|exp_e_v2_flip05|exp_f_v2_flip10|exp_g_v2_flip05_lag48|exp_h_v2_flip05_symbt|exp_i_v6_flip05|exp_j_v6_flip05_lag48|vicreg_v6|noanti_v6) version="$1" ;;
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
eval_dir="$ISHAN_RUN_ROOT/eval"
score_input="$eval_dir/$version.npz"
train_options=()
extract_options=()
if [[ -n "${ISHAN_NUM_EPOCHS:-}" ]]; then
    [[ "$ISHAN_NUM_EPOCHS" =~ ^[1-9][0-9]*$ ]] || { echo 'ISHAN_NUM_EPOCHS must be a positive integer' >&2; exit 2; }
    train_options+=("train.num_epochs=$ISHAN_NUM_EPOCHS")
    extract_options+=(--epoch "$((ISHAN_NUM_EPOCHS - 1))")
fi

cd "$repo_root"
mkdir -p "$ISHAN_RUN_ROOT" "$WANDB_DIR"

case "$action" in
    train)
        python -u -m physics_jepa.train_jepa "$config" \
            'out_path=${oc.env:ISHAN_RUN_ROOT}/checkpoints' \
            'cache_path=${oc.env:ISHAN_RUN_ROOT}/cache' \
            "${train_options[@]}" \
            2>&1 | tee -a "$ISHAN_RUN_ROOT/train.log"
        ;;
    evaluate)
        run_info=$(python -c 'import sys; from physics_jepa.utils.hydra import compose; cfg = compose(sys.argv[1]); print(f"{cfg.dataset.name}-{cfg.dataset.num_frames}frames-{cfg.model.name}-jepa-{cfg.train.run_name}", cfg.dataset.num_frames)' "$config")
        read -r checkpoint_name num_frames <<< "$run_info"
        checkpoint_dir="$ISHAN_RUN_ROOT/checkpoints/$checkpoint_name"
        if [[ "$num_frames" == 16 ]]; then
            extract_options+=(--batch-size 8)
        fi
        python -u scripts/eval/eval_probe.py extract --repo "$repo_root" \
            --config "$config" --ckpt-dir "$checkpoint_dir" --data-dir "$data_dir" \
            --out "$eval_dir" --score-npz "$score_input" "${extract_options[@]}"
        if [[ "${ISHAN_VALIDATION_ONLY:-0}" == 1 ]]; then
            python score.py --data "$data_dir" "$score_input" | tee "$eval_dir/validation.txt"
        else
            python -u scripts/eval/eval_probe.py probe --features "$eval_dir"
            python score.py --data "$data_dir" "$score_input" | tee "$eval_dir/validation.txt"
            python score.py --test --data "$data_dir" "$score_input" | tee "$eval_dir/test.txt"
        fi
        ;;
esac
