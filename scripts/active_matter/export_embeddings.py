"""Run a frozen encoder over every window and save an .npz for score.py.

Usage:
    python scripts/active_matter/export_embeddings.py \
        --config configs/train_activematter_fall26.yaml \
        --ckpt /path/to/ConvEncoder_29.pth --out team.npz

Leave out --ckpt to export a randomly initialised encoder (a useful sanity baseline).
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from physics_jepa.data import WellDatasetForJEPA
from physics_jepa.model import get_model_and_loss_cnn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, nargs="+", default=[1],
                    help="average-pool the 14x14 map to grid x grid (1 -> 128 dims, 2 -> 512); "
                         "several sizes are concatenated, e.g. --grid 1 2 -> 640 dims")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers (use 0 on a Mac)")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    num_frames = cfg.dataset.num_frames
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Encoder, same constructor the repo uses
    encoder, _, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks, num_frames, in_chans=11)
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu")
        encoder.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    encoder.to(device).eval()

    data_dir = os.path.join(os.environ["THE_WELL_DATA_DIR"], "active_matter")
    out = {"num_frames": np.int64(num_frames)}

    for split in ["train", "val", "test"]:
        # stride 1 and no noise, so we get every window exactly once and clean inputs
        ds = WellDatasetForJEPA(data_dir, num_frames, split, resolution=(224, 224), stride=1, noise_std=0.0)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

        X, y = [], []
        with torch.no_grad():
            for batch in loader:
                z = encoder(batch["context"].to(device))       # (B, 128, 14, 14)
                z = torch.cat([F.adaptive_avg_pool2d(z, g).flatten(1) for g in args.grid], dim=1)
                X.append(z.cpu().numpy())
                y.append(batch["physical_params"].numpy())

        out[f"X_{split}"] = np.concatenate(X).astype(np.float32)
        out[f"y_{split}"] = np.concatenate(y).astype(np.float64)        # (alpha, zeta)
        out[f"ids_{split}"] = np.array([f"{f}:{o}:{t}" for f, o, t in ds.index])
        print(split, out[f"X_{split}"].shape, flush=True)

    np.savez(args.out, **out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
