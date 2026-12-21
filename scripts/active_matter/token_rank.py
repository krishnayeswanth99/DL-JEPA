"""Where does the encoder's variance live: across tokens, within samples, or between samples?

SIGReg regularises all tokens together (b t h w -> N). The probe sees the per-sample average.
Total token covariance = within-sample (spatial) covariance + between-sample (pooled) covariance,
so this splits the spectrum into those two parts and reports the effective rank of each.

Usage:
    python scripts/active_matter/token_rank.py --config configs/train_activematter_sigreg.yaml \
        --ckpt /path/to/ConvEncoder_29.pth [--n 512]
Leave out --ckpt for a randomly initialised encoder.
"""

import argparse
import os

import numpy as np
import torch

from physics_jepa.data import WellDatasetForJEPA
from physics_jepa.model import get_model_and_loss_cnn


def rank_stats(C):
    lam = np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)
    p = lam / lam.sum()
    eff = np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
    pr = lam.sum() ** 2 / (lam ** 2).sum()
    cum = np.cumsum(p)
    return eff, pr, np.searchsorted(cum, 0.90) + 1, np.searchsorted(cum, 0.99) + 1, lam.sum()


def spectra(Z):
    """Z: (N, C, H, W) encoder outputs -> dict of (eff.rank, PR, n90, n99, total variance)."""
    Z = Z.reshape(Z.shape[0], Z.shape[1], -1).transpose(0, 2, 1).astype(np.float64)  # (N, tokens, C)
    N, T, C = Z.shape
    mean_all = Z.reshape(-1, C).mean(0)
    means = Z.mean(1)                                     # (N, C) pooled embedding per sample
    tok = Z.reshape(-1, C) - mean_all
    total = tok.T @ tok / (N * T)
    b = means - mean_all
    between = b.T @ b / N
    w = (Z - means[:, None, :]).reshape(-1, C)
    within = w.T @ w / (N * T)                            # total = within + between
    return {"all tokens (SIGReg)": rank_stats(total),
            "within-sample (spatial)": rank_stats(within),
            "between-sample (pooled, probe)": rank_stats(between)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n", type=int, default=512, help="number of val windows to use")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    num_frames = cfg.dataset.num_frames
    device = "cuda" if torch.cuda.is_available() else "cpu"

    encoder, _, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks, num_frames, in_chans=11)
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu")
        encoder.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    encoder.to(device).eval()

    data_dir = os.path.join(os.environ["THE_WELL_DATA_DIR"], "active_matter")
    ds = WellDatasetForJEPA(data_dir, num_frames, "val", resolution=(224, 224), stride=1, noise_std=0.0)
    idx = np.random.default_rng(0).choice(len(ds), size=min(args.n, len(ds)), replace=False)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()),
                                         batch_size=32, num_workers=args.workers)
    Z = []
    with torch.no_grad():
        for batch in loader:
            Z.append(encoder(batch["context"].to(device)).cpu().numpy())   # (B, 128, 14, 14)
    Z = np.concatenate(Z)
    print("encoder output", Z.shape, "ckpt:", args.ckpt or "random init")

    res = spectra(Z)
    tot = res["all tokens (SIGReg)"][4]
    print(f"{'':32s} {'eff.rank':>9s} {'PR':>7s} {'90%':>5s} {'99%':>5s} {'var share':>10s}")
    for name, (eff, pr, n90, n99, var) in res.items():
        print(f"{name:32s} {eff:9.1f} {pr:7.1f} {n90:5d} {n99:5d} {var / tot:10.2f}")


if __name__ == "__main__":
    main()
