#!/usr/bin/env bash
# Train or evaluate one model: bash scripts/run.sh NAME {train|evaluate}
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash scripts/run.sh NAME {train|evaluate}

NAME: final            our criterion + flip invariance (final model)
      final_noflip     our criterion without flip
      vicreg           baseline
      sigreg           baseline
      no_anticollapse  baseline: prediction loss only
      or X for any other configs/train_activematter_X.yaml

Environment:
  THE_WELL_DATA_DIR   parent folder of active_matter (required)
  RUN_ROOT            output folder (default: runs/NAME)
  NUM_EPOCHS          training budget override; use the same value for evaluate
  VALIDATION_ONLY=1   evaluate without scoring the test split
USAGE
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    "") usage >&2; exit 2 ;;
esac
name="$1"; action="${2:-}"
[[ "$action" == train || "$action" == evaluate ]] || { usage >&2; exit 2; }

# The three baselines below use the same encoder as the final model.
case "$name" in
    vicreg)          config_name=vicreg_v6 ;;
    sigreg)          config_name=sigreg_v6 ;;
    no_anticollapse) config_name=noanti_v6 ;;
    *)               config_name="$name" ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="$repo_root/configs/train_activematter_$config_name.yaml"
[[ -f "$config" ]] || { echo "No config for '$name': $config" >&2; usage >&2; exit 2; }
data_dir="${THE_WELL_DATA_DIR:?Set THE_WELL_DATA_DIR to the folder containing active_matter}/active_matter"
data_dir="$(cd "$data_dir" && pwd)"
export THE_WELL_DATA_DIR="$(dirname "$data_dir")"
export RUN_ROOT="${RUN_ROOT:-$repo_root/runs/$name}"
export WANDB_MODE="${WANDB_MODE:-offline}" WANDB_DIR="${WANDB_DIR:-$RUN_ROOT}"
mkdir -p "$RUN_ROOT/eval" "$WANDB_DIR"
cd "$repo_root"

epochs="${NUM_EPOCHS:-}"
[[ -z "$epochs" || "$epochs" =~ ^[1-9][0-9]*$ ]] || { echo 'NUM_EPOCHS must be a positive integer' >&2; exit 2; }

if [[ "$action" == train ]]; then
    # Resumes from last.pt when the same command is run again.
    python -u -m physics_jepa.train_jepa "$config" \
        'out_path=${oc.env:RUN_ROOT}/checkpoints' 'cache_path=${oc.env:RUN_ROOT}/cache' \
        ${epochs:+"train.num_epochs=$epochs"} 2>&1 | tee -a "$RUN_ROOT/train.log"
    exit 0
fi

# Evaluation is a separate process: it loads the frozen encoder and never updates it.
run_info=$(python -c 'import sys; from physics_jepa.utils.hydra import compose; c = compose(sys.argv[1]); print(f"{c.dataset.name}-{c.dataset.num_frames}frames-{c.model.name}-jepa-{c.train.run_name}", c.dataset.num_frames)' "$config")
read -r checkpoint_name num_frames <<< "$run_info"
eval_dir="$RUN_ROOT/eval"
features="$eval_dir/$name.npz"
batch_size=32
[[ "$num_frames" == 16 ]] && batch_size=8
python -u scripts/eval/eval_probe.py extract --repo "$repo_root" --config "$config" \
    --ckpt-dir "$RUN_ROOT/checkpoints/$checkpoint_name" --data-dir "$data_dir" \
    --out "$eval_dir" --score-npz "$features" --batch-size "$batch_size" \
    ${epochs:+--epoch "$((epochs - 1))"}
python score.py --data "$data_dir" "$features" | tee "$eval_dir/validation.txt"
if [[ "${VALIDATION_ONLY:-0}" != 1 ]]; then
    python -u scripts/eval/eval_probe.py probe --features "$eval_dir"
    python score.py --test --data "$data_dir" "$features" | tee "$eval_dir/test.txt"
fi
