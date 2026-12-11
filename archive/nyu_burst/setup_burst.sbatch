#!/usr/bin/env bash
#SBATCH --job-name=active-matter-setup
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=active-matter-setup-%j.log

set -euo pipefail

# Submit from NYU Burst with the course YAML in the same directory:
# sbatch setup_burst.sbatch
cd "${SLURM_SUBMIT_DIR:?Submit this job from NYU Burst with sbatch.}"
course_config="$PWD/train_activematter_fall26.yaml"
scratch_dir="/scratch/${USER:?USER must be set}"
project_dir="$scratch_dir/fall26"
repo_dir="$project_dir/physical-representation-learning"
data_dir="$scratch_dir/data"
baseline_revision="bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db"
dataset_revision="dc3e9135a75b4e5a0d979086219fc97fe668f7a3"
overlay="$project_dir/fall26.ext3"
overlay_template="/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz"

if [[ ! -f "$course_config" || ! -w "$scratch_dir" ]]; then
    printf 'Expected the course YAML in %s and writable scratch at %s.\n' "$PWD" "$scratch_dir" >&2
    exit 1
fi

image="${NYU_BURST_IMAGE:-/share/apps/images/cuda-13.3.1-ubuntu-26.04.sif}"
if [[ ! -r "$image" && -z "${NYU_BURST_IMAGE:-}" ]]; then
    for candidate in /share/apps/images/cuda-12*-ubuntu*.sif /share/apps/images/cuda-13*-ubuntu*.sif; do
        if [[ -r "$candidate" ]]; then
            image="$candidate"
            break
        fi
    done
fi
if [[ ! -r "$image" ]]; then
    printf 'Apptainer image unavailable: %s. Set NYU_BURST_IMAGE to a CUDA SIF on Burst.\n' "$image" >&2
    exit 1
fi

mkdir -p "$project_dir" "$data_dir" "$project_dir/checkpoints" "$project_dir/dataset_cache"
exec 9>"$project_dir/setup.lock"
flock -n 9 || { echo 'A setup job is already running for this project.' >&2; exit 1; }
df -h "$scratch_dir"

if [[ ! -e "$repo_dir" ]]; then
    git clone https://github.com/helenqu/physical-representation-learning.git "$repo_dir"
    git -C "$repo_dir" checkout --detach "$baseline_revision"
fi
git -C "$repo_dir" merge-base --is-ancestor "$baseline_revision" HEAD
repo_config="$repo_dir/configs/train_activematter_fall26.yaml"
if [[ ! -e "$repo_config" ]]; then
    cp "$course_config" "$repo_config"
fi
if ! cmp -s "$course_config" "$repo_config"; then
    printf 'The existing config at %s differs from the uploaded course YAML.\n' "$repo_config" >&2
    exit 1
fi

if [[ ! -e "$overlay" ]]; then
    gzip -dc "$overlay_template" > "$overlay.part"
    mv "$overlay.part" "$overlay"
fi

installer="$project_dir/Miniforge3-Linux-x86_64.sh"
if [[ ! -e "$installer" ]]; then
    curl --fail --location --retry 3 --output "$installer.part" \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    mv "$installer.part" "$installer"
fi

"${NYU_BURST_APPTAINER:-/share/apps/apptainer/1.5.3/bin/apptainer}" exec --fakeroot --bind "$scratch_dir:$scratch_dir" --overlay "$overlay:rw" \
    "$image" /bin/bash -s -- "$repo_dir" "$data_dir" "$installer" "$dataset_revision" <<'CONTAINER'
set -euo pipefail
repo_dir="$1"
export THE_WELL_DATA_DIR="$2"
installer="$3"
dataset_revision="$4"
export HF_HOME="$(dirname "$repo_dir")/huggingface"

conda="/ext3/miniforge3/bin/conda"
env_dir="/ext3/fall26"
if [[ ! -x "$conda" ]]; then
    bash "$installer" -b -u -p /ext3/miniforge3
fi
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$conda" create -y -p "$env_dir" python=3.11 pip
fi
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate "$env_dir"

cd "$repo_dir"
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 \
    torch==2.7.1 torchvision==0.22.1
python -m pip install --no-cache-dir -r requirements.txt 'huggingface_hub>=1,<2'
python -m pip check
python -m pip freeze > "$(dirname "$repo_dir")/environment.freeze.txt"

active_matter="$THE_WELL_DATA_DIR/active_matter"
hf download polymathic-ai/active_matter --repo-type dataset \
    --revision "$dataset_revision" --local-dir "$active_matter"
for split in train valid test; do
    folder="$active_matter/data/$split"
    if [[ ! -d "$folder" ]] || [[ -z "$(find "$folder" -type f \( -name '*.h5' -o -name '*.hdf5' \) -print -quit)" ]]; then
        printf 'Missing HDF5 files in %s\n' "$folder" >&2
        exit 1
    fi
done

python - <<'PY'
from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.data import get_dataset
from physics_jepa.utils.hydra import compose

cfg = compose("configs/train_activematter_fall26.yaml")
assert cfg.dataset.name == "active_matter" and cfg.dataset.num_frames == 4
assert cfg.model.objective == "jepa" and not cfg.train.distributed
assert not cfg.train.include_labels
train = get_dataset(
    cfg.dataset.name,
    cfg.dataset.num_frames,
    split="train",
    resolution=cfg.dataset.resolution,
    offset=cfg.dataset.offset,
)
assert len(train) == 12_950, f"Unexpected training window count: {len(train)}"
sample = train[0]
expected = (cfg.dataset.num_chans, cfg.dataset.num_frames, 224, 224)
assert tuple(sample["context"].shape) == tuple(sample["target"].shape) == expected
print(f"Verified {len(train):,} training windows and context/target shape {expected}.")
PY
CONTAINER

printf '\nSetup complete.\nBaseline: %s\nConfig: %s\nDataset: %s/active_matter\nApptainer image: %s\nOverlay: %s\n' \
    "$(git -C "$repo_dir" rev-parse HEAD)" "$repo_config" "$data_dir" "$image" "$overlay"
