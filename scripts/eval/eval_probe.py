#!/usr/bin/env python
"""
Frozen-encoder evaluation for the active_matter JEPA project.

Protocol (project brief, Section 4 step 3, and Section 6):
  * The encoder is frozen. No finetuning, no gradient ever reaches it.
  * Two read-outs only:
      1. a single linear layer (nn.Linear(d, 2)) trained with MSE loss
      2. kNN regression (mean of the neighbours' targets)
  * Targets: the continuous alpha and zeta, z-scored with statistics computed
    on the TRAIN split only. This is regression, never classification.
  * No MLP heads, no attentive pooling, no learned pooling of any kind.
  * Train split fits the read-out. Val split chooses read-out hyperparameters
    (weight decay, lr, k, metric). Test split is touched once, at the end.

Two stages, so the expensive part (running the encoder over ~52 GB of data)
happens once per checkpoint. Defaults match the fall26 VICReg run on the NYU
burst cluster, so on the cluster the short form is enough:

  # 1) extract pooled embeddings for every split (needs the team repo)
  python eval_probe.py extract --run-name vicreg
  #    = --repo /scratch/$USER/DL-JEPA
  #      --ckpt-dir /scratch/$USER/fall26/checkpoints/active_matter-4frames-cnn-jepa-vicreg
  #      --data-dir $THE_WELL_DATA_DIR/active_matter (else /scratch/$USER/data/active_matter)
  #      --out /scratch/$USER/fall26/eval/<ckpt-dir name>

  #    extract also writes <out>/<run-name>.npz, the input file for the
  #    official scorer score.py (all splits, stride 1). Skip with --no-score-npz.

  # 2) fit and score the linear probe and kNN on the cached features
  python eval_probe.py probe --features /scratch/$USER/fall26/eval/<ckpt-dir name>
  #    results.json -> "score_protocol" / summary.score_*: same Ridge + kNN grid
  #    as score.py (headline numbers). The SGD head and the wide kNN grid are
  #    kept as diagnostics.

  # 2b) official numbers: run the unmodified score.py on the exported file
  python score.py --data $THE_WELL_DATA_DIR/active_matter <out>/<run-name>.npz
  #    (add --test once per final model and keep the receipt line)

  # build the score.py file from features extracted earlier (no GPU)
  python eval_probe.py score-npz --features /scratch/$USER/fall26/eval/<ckpt-dir name>

  # sanity check of the whole pipeline on fake data, no dataset needed
  python eval_probe.py selftest --repo /scratch/$USER/DL-JEPA

Everything that depends on the team repo's interfaces is in the section
marked "HOOKS". Lines tagged ASSUMPTION were re-checked on 2026-12-04 against
the team repo (github.com/krishnayeswanth99/DL-JEPA, branch checkpoint-resume)
and configs/train_activematter_fall26.yaml (num_frames 4, resolution 224).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("alpha", "zeta")  # fixed column order everywhere in this file
SEED = 42  # project rule: seed everything with 42
# Official scorer (score.py) protocol: closed-form Ridge over this lambda grid and
# uniform Euclidean kNN over this k grid, both on train-z-scored features and labels,
# each chosen by mean val MSE. Reported as results["score_protocol"] (headline numbers).
SCORE_PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
SCORE_KS = (5, 10, 20, 50)
SCORE_MAX_DIM = 1024  # score.py rejects embeddings wider than this
TRAJ_BASE = 100_000   # traj id stored in the feature files = fid * TRAJ_BASE + obj

_USER = os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"
_SCRATCH = f"/scratch/{_USER}"
DEFAULT_REPO = os.environ.get("PHYSICS_JEPA_REPO", f"{_SCRATCH}/DL-JEPA")
DEFAULT_CKPT_ROOT = os.environ.get("EVAL_CKPT_ROOT", f"{_SCRATCH}/fall26/checkpoints")
DEFAULT_EVAL_ROOT = os.environ.get("EVAL_OUT_ROOT", f"{_SCRATCH}/fall26/eval")
DEFAULT_DATA_DIR = os.path.join(os.environ.get("THE_WELL_DATA_DIR") or f"{_SCRATCH}/data", "active_matter")
DEFAULT_TRAIN_CONFIG = "configs/train_activematter_fall26.yaml"  # relative to --repo
# train.py names the run dir f"{dataset}-{num_frames}frames-{model.name}-{objective}-{train.run_name}"
RUN_DIR_PREFIX = "active_matter-4frames-cnn-jepa-"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# =============================================================================
# HOOKS: everything that touches the baseline repo lives here
# =============================================================================

def add_repo_to_path(repo: str | None) -> None:
    if repo:
        sys.path.insert(0, str(Path(repo).resolve()))


def _load_yaml_with_defaults(path: Path):
    """
    Loads a training yaml the way Hydra would for our purposes: every entry of
    its `defaults:` list (e.g. `dataset: active_matter`, `model: conv_small`) is
    read from <config dir>/<group>/<name>.yaml and the file itself is merged on
    top (Hydra puts _self_ last when it is not listed). Interpolations such as
    ${oc.env:USER} are left unresolved; we only read architecture/data keys.
    Without this, dataset.num_chans / resolution / offset (which live in
    configs/dataset/active_matter.yaml) would be missing.
    """
    from omegaconf import OmegaConf

    main = OmegaConf.load(path)
    defaults = main.pop("defaults", None) if "defaults" in main else None
    merged = OmegaConf.create({})
    for entry in (defaults or []):
        if isinstance(entry, str):
            if entry == "_self_":
                continue
            sub = path.parent / f"{entry}.yaml"
            if sub.exists():
                merged = OmegaConf.merge(merged, _load_yaml_with_defaults(sub))
            continue
        for group, name in entry.items():
            sub = path.parent / str(group) / f"{name}.yaml"
            if sub.exists():
                merged = OmegaConf.merge(merged, {str(group): OmegaConf.load(sub)})
            else:
                print(f"  note: defaults entry {group}: {name} not found at {sub}, skipped", flush=True)
    return OmegaConf.merge(merged, main)


def load_run_config(ckpt_dir: Path, config_path: str | None, repo: str | None = None):
    """
    Order of preference:
      1. --config if given (a saved config.yaml, or a training yaml with a
         `defaults:` list such as configs/train_activematter_fall26.yaml)
      2. <ckpt_dir>/config.yaml
      3. <repo>/configs/train_activematter_fall26.yaml

    ASSUMPTION / KNOWN REPO QUIRK: physics_jepa/train.py only writes
    config.yaml inside `if not out_path.exists()` at the first ConvEncoder
    save (epoch 1). On the checkpoint-resume branch the epoch-0 last.pt save
    already creates out_path, so config.yaml is normally NOT written. That is
    why we fall back to the training yaml. load_state_dict(strict=True) still
    catches any architecture mismatch.
    We read model.dims, model.num_res_blocks, dataset.num_frames,
    dataset.num_chans, dataset.resolution, dataset.offset and train.fields.
    """
    cands = []
    if config_path:
        cands.append(Path(config_path))
    else:
        cands.append(ckpt_dir / "config.yaml")
        if repo:
            cands.append(Path(repo) / DEFAULT_TRAIN_CONFIG)
    for path in cands:
        if path.exists():
            print(f"config: {path}", flush=True)
            cfg = _load_yaml_with_defaults(path)
            for key in ("model.dims", "model.num_res_blocks", "dataset.num_frames", "dataset.num_chans"):
                node = cfg
                for part in key.split("."):
                    if part not in node:
                        raise KeyError(f"{path} has no {key}; pass --config with the training yaml")
                    node = node[part]
            return cfg
    raise FileNotFoundError(f"no config found (tried {', '.join(map(str, cands))}); pass --config")


def find_encoder_weights(ckpt_dir: Path, epoch: int | None) -> Path:
    """
    ASSUMPTION: weights are saved as `<ComponentClassName>_<epoch>.pth`, so the
    encoder is `ConvEncoder_<epoch>.pth` (or `ConvEncoder_step<i>.pth` when
    train.save_every_steps is set). Epochs are 0-based and saved when
    (epoch+1) % save_every == 0, so a 30-epoch run with save_every 2 ends with
    ConvEncoder_29.pth. With no --epoch we take the highest epoch. If there is
    none, we fall back to last.pt (the resume checkpoint, encoder = model[0]).
    If we swap the encoder class, its file name prefix changes too; pass
    --encoder-path in that case.
    """
    if epoch is not None:
        p = ckpt_dir / f"ConvEncoder_{epoch}.pth"
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    cands = []
    for p in ckpt_dir.glob("ConvEncoder_*.pth"):
        tail = p.stem.split("_", 1)[1]
        if tail.isdigit():
            cands.append((int(tail), p))
    if not cands:
        last = ckpt_dir / "last.pt"
        if last.exists():
            print(f"  no ConvEncoder_<epoch>.pth in {ckpt_dir}, using encoder from {last}", flush=True)
            return last
        raise FileNotFoundError(f"no ConvEncoder_<epoch>.pth or last.pt in {ckpt_dir}")
    return max(cands)[1]


def build_encoder(cfg) -> nn.Module:
    """
    ASSUMPTION: physics_jepa.model.get_model_and_loss_cnn(dims, num_res_blocks,
    num_frames, in_chans, ...) returns (encoder, predictor, loss). We keep only
    the encoder. in_chans follows train.py: len(train.fields) if set, else
    dataset.num_chans (11 for active_matter).

    If we change the encoder architecture, replace the body of this function
    with our own constructor. Nothing else in the file needs to change as long
    as forward(x) takes x of shape (B, C, T, H, W).
    """
    from physics_jepa.model import get_model_and_loss_cnn

    train_cfg = cfg.get("train", {}) or {}
    fields = train_cfg.get("fields", None)
    in_chans = len(fields) if fields is not None else cfg.dataset.num_chans
    encoder, _, _ = get_model_and_loss_cnn(
        list(cfg.model.dims),
        list(cfg.model.num_res_blocks),
        cfg.dataset.num_frames,
        in_chans=in_chans,
    )
    return encoder


def load_encoder_weights(encoder: nn.Module, path: Path) -> None:
    """
    ASSUMPTION: the .pth is a plain state_dict; DDP runs prefix keys with
    'module.', which we strip (same as train.py does when resuming). last.pt
    holds a list of state_dicts; the encoder is the first.
    """
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], (list, tuple)):
        # last.pt from the checkpoint-resume branch: {"epoch", "model": [encoder, predictor], ...}
        print(f"  last.pt is from epoch {sd.get('epoch')}", flush=True)
        sd = sd["model"][0]
    elif isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    encoder.load_state_dict(sd, strict=True)


def prepare_input(ctx: torch.Tensor) -> torch.Tensor:
    """
    ASSUMPTION: the encoder sees the *context* window (C, T, H, W) exactly as
    the training loop does: raw fields from the HDF5 files, no per-channel
    normalisation, and zero-padding in time when T < 4 (train.py `step`).
    We deliberately add NO Gaussian noise here even though the training config
    uses noise_std=1.0: evaluation should be deterministic. If the team wants
    to evaluate on noisy inputs to match training, add it here and say so in
    the report.
    """
    if ctx.shape[2] < 4:
        ctx = F.pad(ctx, (0, 0, 0, 0, 0, 4 - ctx.shape[2]))
    return ctx


def pool_embeddings(z: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    """
    Turns the encoder's feature map into one vector per sample. Fixed,
    parameter-free pooling only (learned/attentive pooling is not allowed).

    ASSUMPTION: at 224x224 input the ConvEncoder squeezes time away and
    returns (B, 128, 14, 14) for both num_frames=16 and num_frames=4 (4-frame
    path: stem keeps 4x224, then T/2 + 112, 56, T/2 + 28 (squeezed), 14 with
    dims [16, 32, 64, 128, 128]). We accept (B, C, H, W) or (B, C, T, H, W)
    and reduce every axis after C.

    modes:
      mean      global average pool -> (B, C). Default; d = 128 for baseline.
      mean_std  concat of spatial mean and std -> (B, 2C). Still pooling, not a
                learned head, but report it as a separate setting.
      flatten   keep the full map -> (B, C*H*W) = 25,088 for the baseline.
                Allowed for a single linear layer but much easier to overfit,
                and kNN in that space is mostly measuring spatial alignment.
    """
    if mode == "flatten":
        return z.flatten(1)
    zf = z.flatten(2)  # (B, C, L)
    if mode == "mean":
        return zf.mean(-1)
    if mode == "mean_std":
        return torch.cat([zf.mean(-1), zf.std(-1, unbiased=False)], dim=1)
    raise ValueError(f"unknown pooling mode {mode}")


# -----------------------------------------------------------------------------
# Data: windows of the active_matter trajectories
# -----------------------------------------------------------------------------

class ActiveMatterWindows(torch.utils.data.Dataset):
    """
    Minimal re-implementation of physics_jepa.data.WellDatasetForJEPA that
    returns only the context window plus labels and a trajectory id, without
    importing `the_well` (which data.py requires at import time).

    ASSUMPTIONS copied from WellDatasetForJEPA:
      * files: <data_dir>/data/{train,valid,test}/*.h5|*.hdf5, sorted by name
      * fields are read group by group in the order t0_fields, t1_fields,
        t2_fields, and inside a group in h5py's (alphabetical) key order; vector
        and tensor components are flattened into channels. For active_matter
        this gives 1 + 2 + 4 + 4 = 11 channels.
      * field arrays are (n_traj, T, H, W, *components); T = 81, H = W = 256
      * the window is bilinearly resized to dataset.resolution (224) with
        F.interpolate(align_corners=False) on the (C, T, H, W) tensor, exactly
        as WellDatasetForJEPA.__getitem__ does. Skipping this would feed the
        encoder 256x256 inputs it never saw (output 16x16 instead of 14x14).
      * a sample is the CONTEXT window [t0, t0+num_frames) starting at t0,
        with t0 stepping by `stride` (dataset.offset = 1 in
        configs/dataset/active_matter.yaml) and t0 + 2*num_frames <= T, i.e.
        the same index the JEPA trained on. With num_frames=4 that is 74
        windows per trajectory, so 175 / 24 / 26 trajectories give
        12,950 / 1,776 / 1,924 windows. (The brief's 8,750 / 1,200 / 1,300 are
        the 16-frame counts, 50 windows per trajectory.)
    Labels are read BY NAME from `scalars/alpha` and `scalars/zeta`, so we do
    not depend on h5 key order (the repo relies on it and drops `L`).
    """

    GROUPS = ("t0_fields", "t1_fields", "t2_fields")

    def __init__(self, data_dir: str | Path, split: str, num_frames: int,
                 stride: int = 1, fields: list[str] | None = None,
                 resolution: int | tuple | None = None):
        import h5py

        split = "valid" if split == "val" else split
        self.root = Path(data_dir) / "data" / split
        self.F = int(num_frames)
        if isinstance(resolution, int):
            resolution = (resolution, resolution)
        self.resolution = tuple(resolution) if resolution is not None else None
        self.n_traj = 0
        paths = sorted(list(self.root.rglob("*.h5")) + list(self.root.rglob("*.hdf5")))
        if not paths:
            raise FileNotFoundError(f"no HDF5 files under {self.root}")

        self.index: list[tuple[int, int, int]] = []
        self.labels_per_file: list[np.ndarray] = []
        self.paths = paths
        with h5py.File(paths[0], "r") as f:
            self.field_paths, self.comp_shapes = [], []
            for g in self.GROUPS:
                if g in f:
                    for name, ds in f[g].items():
                        self.field_paths.append(f"{g}/{name}")
                        self.comp_shapes.append(tuple(ds.shape[4:]))
        if fields is not None:  # optional channel subset by field name
            keep = [i for i, p in enumerate(self.field_paths) if p.split("/")[1] in fields]
            self.field_paths = [self.field_paths[i] for i in keep]
            self.comp_shapes = [self.comp_shapes[i] for i in keep]

        for fid, p in enumerate(paths):
            with h5py.File(p, "r") as f:
                first = f[self.field_paths[0]]
                n_traj, T = int(first.shape[0]), int(first.shape[1])
                lab = np.array([float(np.asarray(f["scalars"][k][()]).reshape(-1)[0])
                                for k in TARGETS], dtype=np.float64)
                self.labels_per_file.append(lab)
                self.n_traj += n_traj
                self.T, self.HW = T, (int(first.shape[2]), int(first.shape[3]))
                for obj in range(n_traj):
                    for t0 in range(0, T - 2 * self.F + 1, stride):
                        self.index.append((fid, obj, t0))
        self._files = {}

    def __len__(self):
        return len(self.index)

    def _file(self, fid):
        import h5py
        if fid not in self._files:
            self._files[fid] = h5py.File(self.paths[fid], "r")
        return self._files[fid]

    def __getitem__(self, i):
        fid, obj, t0 = self.index[i]
        f = self._file(fid)
        chans = []
        for path, comp in zip(self.field_paths, self.comp_shapes):
            a = f[path][obj, t0:t0 + self.F]  # (F, H, W, *comp)
            a = a.reshape(a.shape[0], a.shape[1], a.shape[2], -1)
            chans.append(a)
        x = np.concatenate(chans, axis=-1)  # (F, H, W, C)
        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).permute(3, 0, 1, 2).contiguous()
        if self.resolution is not None and tuple(x.shape[-2:]) != self.resolution:
            # same call as physics_jepa/data.py: (C, T, H, W) treated as (N, C, H, W)
            x = F.interpolate(x, size=self.resolution, mode="bilinear", align_corners=False)
        return {
            "context": x,  # (C, F, H, W)
            "label": torch.from_numpy(self.labels_per_file[fid]),
            "traj": torch.tensor(fid * 100_000 + obj),
            "t0": torch.tensor(t0),
        }


# =============================================================================
# Stage 1: embedding extraction
# =============================================================================

@torch.no_grad()
def extract_split(encoder, ds, device, batch_size, num_workers, pooling, amp):
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, pin_memory=device.type == "cuda")
    feats, labels, trajs, t0s = [], [], [], []
    t_start = time.time()
    for i, b in enumerate(loader):
        x = prepare_input(b["context"].to(device, non_blocking=True))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            z = encoder(x)
        feats.append(pool_embeddings(z.float(), pooling).cpu())
        labels.append(b["label"])
        trajs.append(b["traj"])
        t0s.append(b["t0"])
        if i == 0:
            print(f"  encoder output {tuple(z.shape)} -> pooled {tuple(feats[0].shape)}", flush=True)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(loader)} batches, {time.time() - t_start:.0f}s", flush=True)
    return {
        "feats": torch.cat(feats).numpy().astype(np.float32),
        "labels": torch.cat(labels).numpy().astype(np.float64),
        "traj": torch.cat(trajs).numpy(),
        "t0": torch.cat(t0s).numpy(),
    }


def resolve_paths(args):
    """--ckpt-dir defaults to <EVAL_CKPT_ROOT>/active_matter-4frames-cnn-jepa-<run-name>,
    --out defaults to <EVAL_OUT_ROOT>/<ckpt-dir name>."""
    if not args.ckpt_dir:
        args.ckpt_dir = str(Path(DEFAULT_CKPT_ROOT) / f"{RUN_DIR_PREFIX}{args.run_name}")
    if not args.out:
        args.out = str(Path(DEFAULT_EVAL_ROOT) / Path(args.ckpt_dir).name)
    return args


def cmd_extract(args):
    resolve_paths(args)
    add_repo_to_path(args.repo)
    seed_everything(args.seed)
    if args.device != "cpu" and not torch.cuda.is_available():
        print("WARNING: CUDA not available, falling back to CPU (very slow on real data)", flush=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"checkpoint dir {ckpt_dir} does not exist; "
                                f"ls {DEFAULT_CKPT_ROOT} and pass --ckpt-dir or --run-name")
    print(f"ckpt dir: {ckpt_dir}\ndata dir: {args.data_dir}\nout: {args.out}", flush=True)
    cfg = load_run_config(ckpt_dir, args.config, args.repo)
    enc_path = Path(args.encoder_path) if args.encoder_path else find_encoder_weights(ckpt_dir, args.epoch)

    encoder = build_encoder(cfg)
    load_encoder_weights(encoder, enc_path)
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"encoder {enc_path} ({n_params / 1e6:.2f}M params), frozen", flush=True)

    num_frames = int(cfg.dataset.num_frames)
    stride = int(args.stride if args.stride is not None else cfg.dataset.get("offset", 1) or 1)
    fields = (cfg.get("train", {}) or {}).get("fields", None)
    resolution = cfg.dataset.get("resolution", None)
    print(f"num_frames {num_frames}, stride {stride}, resolution {resolution}, "
          f"in_chans {len(fields) if fields is not None else cfg.dataset.num_chans}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    expected_traj = {"train": 175, "val": 24, "test": 26}  # brief: 8,750/1,200/1,300 at 50 windows each
    counts = {}
    for split in args.splits:
        ds = ActiveMatterWindows(args.data_dir, split, num_frames, stride, fields, resolution)
        print(f"[{split}] {len(ds)} windows from {ds.n_traj} trajectories in {len(ds.paths)} files "
              f"(T={ds.T}, raw {ds.HW[0]}x{ds.HW[1]} -> {resolution})", flush=True)
        if ds.n_traj != expected_traj[split]:
            print(f"  WARNING: expected {expected_traj[split]} {split} trajectories, got {ds.n_traj}", flush=True)
        counts[split] = {"windows": len(ds), "trajectories": ds.n_traj}
        res = extract_split(encoder, ds, device, args.batch_size, args.num_workers, args.pooling, args.amp)
        np.savez(out / f"{split}.npz", **res)
    meta = {
        "ckpt_dir": str(ckpt_dir), "encoder_path": str(enc_path), "num_frames": num_frames,
        "stride": stride, "resolution": resolution, "pooling": args.pooling, "amp": args.amp,
        "seed": args.seed, "targets": TARGETS, "n_encoder_params": n_params, "counts": counts,
        "input_noise": 0.0, "data_dir": str(args.data_dir),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved features to {out}")
    if args.no_score_npz:
        return
    if set(args.splits) != {"train", "val", "test"} or stride != 1:
        print("score.py file not written: it needs train, val and test extracted with stride 1", flush=True)
        return
    write_score_npz(out, args.data_dir, args.score_npz or default_score_npz_path(out), num_frames)


# =============================================================================
# Export for the official scorer (score.py). score.py itself is never modified.
# =============================================================================

def default_score_npz_path(feat_dir: Path) -> Path:
    """<features>/<run-name>.npz. score.py prints the file name in its table and
    receipt, so it is named after the run (e.g. vicreg.npz), not the long run dir."""
    name = Path(feat_dir).name
    name = name[len(RUN_DIR_PREFIX):] if name.startswith(RUN_DIR_PREFIX) else name
    return Path(feat_dir) / f"{name or 'features'}.npz"


def write_score_npz(feat_dir, data_dir, out_path, num_frames: int | None = None) -> Path:
    """
    Converts <feat_dir>/{train,val,test}.npz (feats, labels, traj, t0) into the
    single file score.py expects:
        X_<split> (N, d) float32, y_<split> (N, 2) raw alpha/zeta,
        ids_<split> "<hdf5 file name>:<object>:<t0>" (unicode), num_frames (int).
    The HDF5 files are listed exactly as ActiveMatterWindows and score.py list
    them (sorted rglob of *.h5 + *.hdf5), so fid in traj maps to the same file.
    score.py re-checks every id and label, so a mistake here makes it refuse
    the file rather than score it wrongly.
    """
    feat_dir, out_path = Path(feat_dir), Path(out_path)
    meta_p = feat_dir / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    if num_frames is None:
        if "num_frames" not in meta:
            raise ValueError("num_frames unknown: no meta.json in the features dir, pass --num-frames")
        num_frames = int(meta["num_frames"])
    elif "num_frames" in meta and int(meta["num_frames"]) != int(num_frames):
        raise ValueError(f"num_frames {num_frames} but meta.json says {meta['num_frames']}")
    if int(meta.get("stride", 1)) != 1:
        raise ValueError("score.py needs every stride-1 window; re-extract with --stride 1")

    out = {"num_frames": np.int64(num_frames)}
    for split in ("train", "val", "test"):
        d = np.load(feat_dir / f"{split}.npz", allow_pickle=False)
        X, y, traj, t0 = d["feats"], d["labels"], d["traj"], d["t0"]
        folder = Path(data_dir) / "data" / ("valid" if split == "val" else split)
        names = [p.name for p in sorted(list(folder.rglob("*.h5")) + list(folder.rglob("*.hdf5")))]
        if not names:
            raise FileNotFoundError(f"no HDF5 files under {folder}")
        if len(set(names)) != len(names):
            raise ValueError(f"{split}: duplicate HDF5 file names, ids 'file:object:t0' would be ambiguous")
        fid, obj = traj // TRAJ_BASE, traj % TRAJ_BASE
        if int(fid.max()) >= len(names):
            raise ValueError(f"{split}: features reference file #{int(fid.max())} but only {len(names)} files "
                             f"under {folder}; is --data-dir the folder used for extraction?")
        if X.ndim != 2 or X.shape[1] > SCORE_MAX_DIM:
            raise ValueError(f"{split}: feats shape {X.shape}, score.py needs N x d with d <= {SCORE_MAX_DIM}")
        ids = np.array([f"{names[f]}:{o}:{t}" for f, o, t in zip(fid, obj, t0)], dtype=str)
        if len(set(ids.tolist())) != len(ids):
            raise ValueError(f"{split}: duplicate windows in the features")
        out[f"X_{split}"] = X.astype(np.float32)
        out[f"y_{split}"] = y.astype(np.float64)
        out[f"ids_{split}"] = ids
        print(f"  score.py [{split}] {len(ids)} rows, d={X.shape[1]}, e.g. {ids[0]}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    print(f"wrote score.py input {out_path} (num_frames={num_frames})", flush=True)
    return out_path


def cmd_score_npz(args):
    fdir = Path(args.features)
    data_dir = args.data_dir
    if data_dir is None:
        meta_p = fdir / "meta.json"
        data_dir = json.loads(meta_p.read_text()).get("data_dir") if meta_p.exists() else None
        data_dir = data_dir or DEFAULT_DATA_DIR
    write_score_npz(fdir, data_dir, args.out or default_score_npz_path(fdir), args.num_frames)


# =============================================================================
# Stage 2: read-outs
# =============================================================================

def zscore_stats(x: np.ndarray):
    mu = x.mean(0)
    sd = x.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def mse_per_target(pred: torch.Tensor, y: torch.Tensor) -> dict:
    per = ((pred - y) ** 2).mean(0).cpu().numpy()
    out = {f"mse_{t}": float(v) for t, v in zip(TARGETS, per)}
    out["mse"] = float(per.mean())
    return out


def train_linear(Xtr, Ytr, Xva, Yva, lr, wd, epochs, batch_size, seed, device):
    """A single nn.Linear(d, 2) trained with MSE. Nothing else."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    head = nn.Linear(d, len(TARGETS)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    n = Xtr.shape[0]
    steps = epochs * math.ceil(n / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g).to(device)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            loss = F.mse_loss(head(Xtr[idx]), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    head.eval()
    with torch.no_grad():
        return head, mse_per_target(head(Xva), Yva)


def ridge_closed_form(Xtr, Ytr, lam):
    """Sanity check only: exact least squares with L2, should be close to the
    best SGD linear probe. If SGD is much worse, the optimiser settings are off."""
    X = torch.cat([Xtr, torch.ones(len(Xtr), 1, device=Xtr.device)], 1).double()
    A = X.T @ X + lam * torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
    A[-1, -1] -= lam  # do not penalise the bias
    W = torch.linalg.solve(A, X.T @ Ytr.double())
    return lambda Z: (torch.cat([Z, torch.ones(len(Z), 1, device=Z.device)], 1).double() @ W).float()


def knn_predict(Xtr, Ytr, Xq, k, metric, weighting, chunk=2048):
    """kNN regression: average (or distance-weighted average) of neighbours' targets."""
    if metric == "cosine":
        A = F.normalize(Xtr, dim=1)
    preds = []
    for s in range(0, len(Xq), chunk):
        q = Xq[s:s + chunk]
        if metric == "cosine":
            sim = F.normalize(q, dim=1) @ A.T
            val, idx = sim.topk(k, dim=1)
            dist = 1 - val
        else:
            d2 = torch.cdist(q, Xtr)
            dist, idx = d2.topk(k, dim=1, largest=False)
        nb = Ytr[idx]  # (q, k, 2)
        if weighting == "distance":
            w = 1.0 / (dist + 1e-6)
            w = w / w.sum(1, keepdim=True)
            preds.append((nb * w.unsqueeze(-1)).sum(1))
        else:
            preds.append(nb.mean(1))
    return torch.cat(preds)


def score_protocol(T: dict) -> dict:
    """Same read-outs and selection as the official score.py, on the same
    standardised tensors: Ridge (unpenalised bias, equivalent to sklearn's
    Ridge with fit_intercept) and uniform Euclidean kNN, picked by mean val MSE.
    Use these numbers in the report; the SGD head and the wider kNN grid below
    are diagnostics."""
    Xtr, Ytr = T["train"]
    Xva, Yva = T["val"]
    out = {}
    fits = {lam: ridge_closed_form(Xtr, Ytr, lam) for lam in SCORE_PENALTIES}
    lam = min(SCORE_PENALTIES, key=lambda l: mse_per_target(fits[l](Xva), Yva)["mse"])
    out["linear"] = {"selected": {"ridge_lambda": lam}}
    out["linear"].update({s: mse_per_target(fits[lam](X), Y) for s, (X, Y) in T.items()})
    k = min(SCORE_KS, key=lambda k: mse_per_target(
        knn_predict(Xtr, Ytr, Xva, k, "euclidean", "uniform"), Yva)["mse"])
    out["knn"] = {"selected": {"k": k, "metric": "euclidean", "weighting": "uniform"}}
    out["knn"].update({s: mse_per_target(knn_predict(Xtr, Ytr, X, k, "euclidean", "uniform"), Y)
                       for s, (X, Y) in T.items() if s != "train"})
    return out


def rankme(X: torch.Tensor, eps=1e-7) -> float:
    """RankMe (Garrido et al. 2022): exp entropy of normalised singular values.
    Computed on raw (unstandardised) pooled features as a collapse diagnostic."""
    s = torch.linalg.svdvals(X.double() - X.double().mean(0))
    p = s / (s.sum() + eps) + eps
    return float(torch.exp(-(p * p.log()).sum()))


def per_trajectory(pred, y, traj):
    """Average window predictions within each trajectory (diagnostic only;
    the official number is the per-window MSE)."""
    t = torch.as_tensor(traj, device=pred.device)
    uniq, inv = torch.unique(t, return_inverse=True)
    P = torch.zeros(len(uniq), pred.shape[1], device=pred.device).index_add_(0, inv, pred)
    Yt = torch.zeros_like(P).index_add_(0, inv, y)
    c = torch.zeros(len(uniq), device=pred.device).index_add_(0, inv, torch.ones_like(inv, dtype=pred.dtype))
    return mse_per_target(P / c[:, None], Yt / c[:, None])


def cmd_probe(args):
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    fdir = Path(args.features)
    data = {s: dict(np.load(fdir / f"{s}.npz")) for s in ("train", "val", "test") if (fdir / f"{s}.npz").exists()}
    assert "train" in data and "val" in data, "need train.npz and val.npz"

    # z-score targets AND features with TRAIN statistics only. Feature
    # standardisation is an affine map, so linear-on-standardised is still a
    # single linear layer on the raw embedding; it just makes kNN distances and
    # weight decay behave sensibly across checkpoints.
    y_mu, y_sd = zscore_stats(data["train"]["labels"])
    x_mu, x_sd = zscore_stats(data["train"]["feats"])
    raw_sd = data["train"]["feats"].std(0)  # before zscore_stats replaces ~0 stds with 1
    T = {}
    for s, d in data.items():
        T[s] = (
            torch.tensor((d["feats"] - x_mu) / x_sd, dtype=torch.float32, device=device),
            torch.tensor((d["labels"] - y_mu) / y_sd, dtype=torch.float32, device=device),
        )
    Xtr, Ytr = T["train"]
    Xva, Yva = T["val"]
    raw_tr = torch.tensor(data["train"]["feats"], device=device)

    results = {
        "label_stats_train": {"mean": dict(zip(TARGETS, y_mu.tolist())), "std": dict(zip(TARGETS, y_sd.tolist()))},
        "n": {s: int(len(d["feats"])) for s, d in data.items()},
        "dim": int(Xtr.shape[1]),
        "collapse": {
            "rankme_train": rankme(raw_tr),
            "frac_dims_std_below_1e-3": float((raw_sd < 1e-3).mean()),
        },
        "predict_train_mean": {s: mse_per_target(torch.zeros_like(y), y) for s, (_, y) in T.items()},
    }
    print(json.dumps({k: results[k] for k in ("n", "dim", "collapse")}, indent=2))

    # ---- linear probe: grid on val, refit nothing (fit on train only) ----
    grid = []
    for lr in args.lin_lrs:
        for wd in args.lin_wds:
            head, m = train_linear(Xtr, Ytr, Xva, Yva, lr, wd, args.lin_epochs, args.lin_batch, args.seed, device)
            grid.append({"lr": lr, "wd": wd, **m})
            print(f"linear lr={lr:g} wd={wd:g}: val mse {m['mse']:.4f}", flush=True)
            if m["mse"] == min(g["mse"] for g in grid):
                best_head, best_cfg = head, {"lr": lr, "wd": wd}
    lin = {"grid_val": grid, "selected": best_cfg}
    with torch.no_grad():
        for s, (X, Y) in T.items():
            p = best_head(X)
            lin[s] = mse_per_target(p, Y)
            lin[s + "_per_trajectory"] = per_trajectory(p, Y, data[s]["traj"])
    ridge = {}
    for lam in args.ridge_lams:
        f = ridge_closed_form(Xtr, Ytr, lam)
        ridge[str(lam)] = {s: mse_per_target(f(X), Y)["mse"] for s, (X, Y) in T.items() if s != "test"}
    lin["ridge_closed_form_sanity"] = ridge
    results["linear"] = lin

    # ---- kNN: grid on val ----
    grid = []
    for metric in args.knn_metrics:
        for weighting in args.knn_weightings:
            for k in args.knn_ks:
                if k > len(Xtr):
                    continue
                m = mse_per_target(knn_predict(Xtr, Ytr, Xva, k, metric, weighting), Yva)
                grid.append({"k": k, "metric": metric, "weighting": weighting, **m})
    best = min(grid, key=lambda g: g["mse"])
    sel = {k: best[k] for k in ("k", "metric", "weighting")}
    print(f"knn selected {sel}: val mse {best['mse']:.4f}", flush=True)
    knn = {"grid_val": grid, "selected": sel}
    for s, (X, Y) in T.items():
        p = knn_predict(Xtr, Ytr, X, sel["k"], sel["metric"], sel["weighting"]) if s != "train" else None
        if p is None:
            continue  # train-on-train kNN is trivially optimistic, skip
        knn[s] = mse_per_target(p, Y)
        knn[s + "_per_trajectory"] = per_trajectory(p, Y, data[s]["traj"])
    results["knn"] = knn

    # ---- official score.py protocol (headline numbers) ----
    sp = score_protocol(T)
    results["score_protocol"] = sp
    print(f"score.py protocol: linear (ridge lambda={sp['linear']['selected']['ridge_lambda']:g}) "
          f"val mse {sp['linear']['val']['mse']:.4f}; kNN (k={sp['knn']['selected']['k']}) "
          f"val mse {sp['knn']['val']['mse']:.4f}", flush=True)

    summary = {"score_linear_val_mse": sp["linear"]["val"]["mse"], "score_knn_val_mse": sp["knn"]["val"]["mse"],
               "linear_val_mse": lin["val"]["mse"], "knn_val_mse": knn["val"]["mse"]}
    if "test" in T:
        summary.update({"score_linear_test_mse": sp["linear"]["test"]["mse"],
                        "score_knn_test_mse": sp["knn"]["test"]["mse"],
                        "linear_test_mse": lin["test"]["mse"], "knn_test_mse": knn["test"]["mse"]})
    results["summary"] = summary
    meta_p = fdir / "meta.json"
    results["meta"] = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    results["probe_args"] = {k: v for k, v in vars(args).items() if k != "func"}

    out = Path(args.out) if args.out else fdir / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")
    if args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.wandb_name, job_type="eval",
                         config={**results["meta"], **results["probe_args"]})
        run.log({**summary, **{f"collapse/{k}": v for k, v in results["collapse"].items()}})
        run.finish()


# =============================================================================
# Self-test: fake HDF5 files in the repo's layout + a randomly initialised
# encoder, run through both stages. Checks plumbing, not numbers.
# =============================================================================

def _write_fake_split(root: Path, split: str, n_files: int, T: int, H: int, rng):
    import h5py
    d = root / "data" / split
    d.mkdir(parents=True, exist_ok=True)
    alphas = [-1.0, -2.0, -3.0, -4.0, -5.0]
    zetas = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0]
    for i in range(n_files):
        a, z = rng.choice(alphas), rng.choice(zetas)
        with h5py.File(d / f"active_matter_L_10.0_zeta_{z}_alpha_{a}_{i}.hdf5", "w") as f:
            n = 1
            # signal correlated with the labels so the probes have something to find
            base = rng.normal(size=(n, T, H, H)).astype(np.float32)
            f.create_dataset("t0_fields/concentration", data=base + 0.3 * a)
            f.create_dataset("t1_fields/velocity", data=rng.normal(size=(n, T, H, H, 2)).astype(np.float32) * (1 + 0.05 * z))
            f.create_dataset("t2_fields/D", data=rng.normal(size=(n, T, H, H, 2, 2)).astype(np.float32))
            f.create_dataset("t2_fields/E", data=rng.normal(size=(n, T, H, H, 2, 2)).astype(np.float32))
            f.create_dataset("scalars/L", data=10.0)
            f.create_dataset("scalars/alpha", data=a)
            f.create_dataset("scalars/zeta", data=z)


def cmd_selftest(args):
    """
    Mirrors the fall26 setup: 4-frame encoder with dims [16,32,64,128,128],
    NO config.yaml in the run dir (train.py usually doesn't write one), config
    read from a training yaml with a `defaults:` list, raw frames resized to
    dataset.resolution, DDP-style keys, highest-epoch pick, last.pt fallback.
    """
    import tempfile
    from omegaconf import OmegaConf

    add_repo_to_path(args.repo)
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    tmp = Path(tempfile.mkdtemp(prefix="eval_probe_selftest_"))
    data_dir = tmp / "active_matter"
    T, H, RES = 40, 40, 32  # 40 frames -> 33 windows of 4+4 per trajectory; 40x40 resized to 32x32
    for split, n in (("train", 12), ("valid", 4), ("test", 4)):
        _write_fake_split(data_dir, split, n, T, H, rng)

    # fake repo-style config tree: training yaml + defaults groups
    cdir = tmp / "configs"
    (cdir / "dataset").mkdir(parents=True)
    (cdir / "model").mkdir()
    OmegaConf.save(OmegaConf.create({"name": "active_matter", "num_frames": 4, "num_frames_per_patch": 2,
                                     "num_chans": 11, "resolution": RES, "offset": 1}),
                   cdir / "dataset" / "active_matter.yaml")
    OmegaConf.save(OmegaConf.create({"dims": [16, 32, 64, 128], "num_res_blocks": [3, 3, 9, 3], "name": "cnn"}),
                   cdir / "model" / "conv_small.yaml")
    (cdir / "train_fake.yaml").write_text(
        "defaults:\n  - dataset: active_matter\n  - model: conv_small\n  - ft: linear\n\n"
        "dataset:\n  num_frames: 4\n\nmodel:\n  objective: jepa\n"
        "  dims: [16, 32, 64, 128, 128]\n  num_res_blocks: [1, 1, 1, 1, 1]\n\n"
        "train:\n  run_name: vicreg\n\nout_path: /scratch/${oc.env:USER}/fall26/checkpoints\n")
    cfg = _load_yaml_with_defaults(cdir / "train_fake.yaml")
    assert list(cfg.model.dims) == [16, 32, 64, 128, 128], "training yaml must override model defaults"
    assert cfg.dataset.num_chans == 11 and cfg.dataset.resolution == RES, "dataset defaults not merged"

    ckpt = tmp / "ckpt" / f"{RUN_DIR_PREFIX}vicreg"
    ckpt.mkdir(parents=True)
    enc = build_encoder(cfg)
    torch.save(enc.state_dict(), ckpt / "ConvEncoder_1.pth")
    torch.save({"module." + k: v for k, v in enc.state_dict().items()}, ckpt / "ConvEncoder_29.pth")  # DDP keys
    torch.save(enc.state_dict(), ckpt / "ConvPredictor_29.pth")  # must be ignored by the glob

    p = build_parser()
    feats = tmp / "features"
    cmd_extract(p.parse_args(["extract", "--repo", args.repo or "", "--ckpt-dir", str(ckpt),
                              "--config", str(cdir / "train_fake.yaml"),
                              "--data-dir", str(data_dir), "--out", str(feats), "--device", "cpu",
                              "--batch-size", "8", "--num-workers", "0"]))
    meta = json.loads((feats / "meta.json").read_text())
    assert meta["encoder_path"].endswith("ConvEncoder_29.pth"), "should pick highest epoch"
    assert meta["num_frames"] == 4 and meta["resolution"] == RES
    tr = np.load(feats / "train.npz")
    assert tr["feats"].shape == (12 * 33, 128), tr["feats"].shape
    assert set(np.unique(tr["labels"][:, 0])) <= {-1, -2, -3, -4, -5}, "alpha column wrong"
    assert set(np.unique(tr["labels"][:, 1])) <= set(range(1, 18, 2)), "zeta column wrong"

    # dataset check: resized 4-frame context window, first frames of the trajectory
    ds = ActiveMatterWindows(data_dir, "val", 4, 1, None, RES)
    x = ds[0]["context"]
    assert tuple(x.shape) == (11, 4, RES, RES), x.shape
    assert len(ds) == 4 * 33 and ds.n_traj == 4

    # encoder output on a real-resolution input: (B, 128, 14, 14)
    with torch.no_grad():
        z = enc.eval()(torch.zeros(1, 11, 4, 224, 224))
    assert tuple(z.shape) == (1, 128, 14, 14), z.shape

    # last.pt fallback, and missing config.yaml falls back to <repo>/configs/train_activematter_fall26.yaml
    ckpt2 = tmp / "ckpt" / f"{RUN_DIR_PREFIX}lastonly"
    ckpt2.mkdir()
    torch.save({"epoch": 7, "model": [enc.state_dict(), {}], "optimizer": {}, "lr_scheduler": None},
               ckpt2 / "last.pt")
    fake_repo = tmp / "repo"
    (fake_repo / "configs").mkdir(parents=True)
    import shutil
    shutil.copytree(cdir / "dataset", fake_repo / "configs" / "dataset")
    shutil.copytree(cdir / "model", fake_repo / "configs" / "model")
    shutil.copy(cdir / "train_fake.yaml", fake_repo / DEFAULT_TRAIN_CONFIG)
    assert load_run_config(ckpt2, None, str(fake_repo)).dataset.num_frames == 4
    assert find_encoder_weights(ckpt2, None).name == "last.pt"
    enc2 = build_encoder(cfg)
    load_encoder_weights(enc2, ckpt2 / "last.pt")

    cmd_probe(p.parse_args(["probe", "--features", str(feats), "--device", "cpu",
                            "--lin-epochs", "20", "--lin-lrs", "1e-2", "--lin-wds", "0", "1e-2"]))
    r = json.loads((feats / "results.json").read_text())
    for key in ("score_linear_val_mse", "score_knn_val_mse", "score_linear_test_mse", "score_knn_test_mse",
                "linear_val_mse", "knn_val_mse", "linear_test_mse", "knn_test_mse"):
        assert math.isfinite(r["summary"][key]), key
    assert r["probe_args"]["seed"] == SEED

    # score.py export written by extract: every stride-1 window once, ids match the files
    npz = np.load(default_score_npz_path(feats))
    assert int(npz["num_frames"]) == 4
    for split, folder, n in (("train", "train", 12), ("val", "valid", 4), ("test", "test", 4)):
        names = sorted(p.name for p in (data_dir / "data" / folder).glob("*.hdf5"))
        expected = {f"{nm}:0:{t}" for nm in names for t in range(T - 2 * 4 + 1)}
        ids = npz[f"ids_{split}"].tolist()
        assert len(ids) == len(expected) and set(ids) == expected, f"score.py ids wrong for {split}"
        assert npz[f"X_{split}"].shape == (n * 33, 128)
    # standalone subcommand reproduces the same file
    again = tmp / "again.npz"
    cmd_score_npz(p.parse_args(["score-npz", "--features", str(feats), "--out", str(again)]))
    assert all(np.array_equal(npz[k], np.load(again)[k]) for k in npz.files)
    print(f"\nSELFTEST OK (artifacts in {tmp})")


# =============================================================================

def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="run the frozen encoder and cache pooled embeddings")
    e.add_argument("--repo", default=DEFAULT_REPO, help="path to the team repo (default $PHYSICS_JEPA_REPO or /scratch/$USER/DL-JEPA)")
    e.add_argument("--run-name", default="vicreg",
                   help="train.run_name of the run; used only when --ckpt-dir is not given")
    e.add_argument("--ckpt-dir", default=None,
                   help=f"run dir with ConvEncoder_<epoch>.pth (default {DEFAULT_CKPT_ROOT}/{RUN_DIR_PREFIX}<run-name>)")
    e.add_argument("--config", default=None,
                   help=f"config yaml (default <ckpt-dir>/config.yaml, else <repo>/{DEFAULT_TRAIN_CONFIG})")
    e.add_argument("--encoder-path", default=None, help="override path to encoder weights")
    e.add_argument("--epoch", type=int, default=None, help="epoch to load (default: latest)")
    e.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="folder holding data/{train,valid,test}")
    e.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    e.add_argument("--stride", type=int, default=None, help="window stride (default: dataset.offset from config, else 1)")
    e.add_argument("--pooling", default="mean", choices=["mean", "mean_std", "flatten"])
    e.add_argument("--batch-size", type=int, default=32)
    e.add_argument("--num-workers", type=int, default=4)
    e.add_argument("--amp", action="store_true", help="bf16 autocast for the encoder forward")
    e.add_argument("--device", default="cuda")
    e.add_argument("--seed", type=int, default=SEED)
    e.add_argument("--out", default=None, help=f"features dir (default {DEFAULT_EVAL_ROOT}/<ckpt-dir name>)")
    e.add_argument("--score-npz", default=None,
                   help="where to write the score.py input file (default <out>/<run-name>.npz)")
    e.add_argument("--no-score-npz", action="store_true", help="do not write the score.py input file")
    e.set_defaults(func=cmd_extract)

    q = sub.add_parser("probe", help="fit linear probe + kNN on cached embeddings")
    q.add_argument("--features", required=True)
    q.add_argument("--out", default=None)
    q.add_argument("--device", default="cuda")
    q.add_argument("--seed", type=int, default=SEED)
    q.add_argument("--lin-lrs", type=float, nargs="+", default=[1e-3, 1e-2])
    q.add_argument("--lin-wds", type=float, nargs="+", default=[0.0, 1e-4, 1e-3, 1e-2, 1e-1])
    q.add_argument("--lin-epochs", type=int, default=100)
    q.add_argument("--lin-batch", type=int, default=256)
    q.add_argument("--ridge-lams", type=float, nargs="+", default=[1e-3, 1e-1, 1e1, 1e3])
    q.add_argument("--knn-ks", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100, 200])
    q.add_argument("--knn-metrics", nargs="+", default=["cosine", "euclidean"])
    q.add_argument("--knn-weightings", nargs="+", default=["uniform", "distance"])
    q.add_argument("--wandb-project", default=None)
    q.add_argument("--wandb-name", default=None)
    q.set_defaults(func=cmd_probe)

    s = sub.add_parser("selftest", help="end-to-end check on fake data")
    s.add_argument("--repo", default=DEFAULT_REPO)
    s.set_defaults(func=cmd_selftest)

    c = sub.add_parser("score-npz", help="build the score.py input file from already extracted features")
    c.add_argument("--features", required=True, help="extract output dir with train/val/test.npz")
    c.add_argument("--data-dir", default=None,
                   help="folder holding data/{train,valid,test} (default: meta.json data_dir, else the extract default)")
    c.add_argument("--num-frames", type=int, default=None, help="default: from meta.json")
    c.add_argument("--out", default=None, help="output .npz (default <features>/<run-name>.npz)")
    c.set_defaults(func=cmd_score_npz)
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    a.func(a)
