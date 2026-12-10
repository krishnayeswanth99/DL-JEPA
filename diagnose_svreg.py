"""Measure collapse in frozen SVReg encoder checkpoints on train and validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def context_batch(samples):
    return torch.stack([sample["context"] for sample in samples])


def covariance_summary(centered):
    covariance = centered.T @ centered / len(centered)
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1].clip(min=0)
    total = eigenvalues.sum()
    probability = eigenvalues[eigenvalues > 0] / total
    return {
        "eigenvalues": eigenvalues.tolist(),
        "effective_rank": float(np.exp(-probability @ np.log(probability))) if total else 0.0,
        "top_1_variance_fraction": float(probability[:1].sum()),
        "top_5_variance_fraction": float(probability[:5].sum()),
        "rms_per_feature": float(np.sqrt(total / centered.shape[1])),
    }


def diagnose(maps):
    maps = np.asarray(maps, dtype=np.float64)
    if maps.ndim != 3 or len(maps) < 2 or not np.isfinite(maps).all():
        raise ValueError("Expected finite maps shaped [clips, positions, channels].")

    pooled = maps.mean(axis=1)
    centered = pooled - pooled[:1]
    centered -= centered.mean(axis=0)
    clip_stats = covariance_summary(centered)
    rms = np.sqrt(np.mean(pooled**2))
    clip_stats["rms_spread_fraction"] = clip_stats["rms_per_feature"] / rms if rms else 0.0
    norms = np.linalg.norm(pooled, axis=1)
    if np.all(norms > 0):
        unit_sum = (pooled / norms[:, None]).sum(axis=0)
        n = len(pooled)
        clip_stats["mean_pairwise_cosine"] = float(np.clip((unit_sum @ unit_sum - n) / (n * (n - 1)), -1, 1))
    else:
        clip_stats["mean_pairwise_cosine"] = None

    tokens = maps - maps.mean(axis=(0, 1))
    at_same_position = maps - maps[:1]
    at_same_position -= at_same_position.mean(axis=0)
    token_stats = covariance_summary(tokens.reshape(-1, maps.shape[-1]))
    position_stats = covariance_summary(at_same_position.reshape(-1, maps.shape[-1]))
    token_rms = token_stats["rms_per_feature"]
    position_stats["fraction_of_total_map_variance"] = (
        (position_stats["rms_per_feature"] / token_rms) ** 2 if token_rms else 0.0
    )
    return {"clip_means": clip_stats, "all_positions": token_stats, "same_position": position_stats}


@torch.inference_mode()
def run(args):
    from omegaconf import OmegaConf
    from physics_jepa.data import get_dataset
    from physics_jepa.utils.model_utils import ConvEncoder

    cfg = OmegaConf.load(args.run_dir / "run.yaml").course_config
    channels = cfg.model.dims[-1]
    encoders = {}
    for epoch in args.epochs:
        encoder = ConvEncoder(
            dims=cfg.model.dims, in_chans=cfg.dataset.num_chans,
            num_res_blocks=cfg.model.num_res_blocks, num_frames=cfg.dataset.num_frames,
        )
        checkpoint = args.run_dir / f"encoder-epoch-{epoch:02d}.pt"
        encoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        encoders[epoch] = encoder.to(args.device).eval().requires_grad_(False)

    result = {"dimensions": channels, "num_frames": cfg.dataset.num_frames, "splits": {}}
    for split in ("train", "val"):
        dataset = get_dataset(
            cfg.dataset.name, cfg.dataset.num_frames, split=split,
            resolution=cfg.dataset.resolution, offset=cfg.dataset.offset, noise_std=0.0,
        )
        count = min(args.windows, len(dataset))
        indices = ((np.arange(count) + 0.5) * len(dataset) / count).astype(int).tolist()
        ids = [dataset.index[index] for index in indices]
        split_result = {
            "available_windows": len(dataset), "sample_windows": count,
            "files": len({row[0] for row in ids}), "trajectories": len({row[:2] for row in ids}),
            "sample_ids": ids, "epochs": {},
        }
        loader = DataLoader(
            Subset(dataset, indices), batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=args.device.type == "cuda", collate_fn=context_batch,
        )
        features = {epoch: [] for epoch in encoders}
        print(f"Encoding {count} {split} windows from {split_result['trajectories']} trajectories")
        for windows in loader:
            windows = windows.to(args.device, non_blocking=True)
            for epoch, encoder in encoders.items():
                maps = encoder(windows).flatten(2).transpose(1, 2)
                features[epoch].append(maps.cpu().numpy())

        for epoch, arrays in features.items():
            metrics = diagnose(np.concatenate(arrays))
            split_result["epochs"][epoch] = metrics
            clip = metrics["clip_means"]
            position = metrics["same_position"]
            print(f"epoch {epoch:02d} {split}: "
                  f"clip RMS spread={clip['rms_per_feature']:.6g}, "
                  f"clip spread/norm={clip['rms_spread_fraction']:.6g}, "
                  f"cosine={clip['mean_pairwise_cosine']}, "
                  f"clip rank={clip['effective_rank']:.4f}/{channels}, "
                  f"clip top 1={clip['top_1_variance_fraction']:.6g}, "
                  f"clip top 5={clip['top_5_variance_fraction']:.6g}, "
                  f"map rank={metrics['all_positions']['effective_rank']:.4f}/{channels}, "
                  f"same-position variance={position['fraction_of_total_map_variance']:.6g}")
        result["splits"][split] = split_result

    destination = args.run_dir / "collapse_diagnostics.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    print(f"Saved collapse diagnostics to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--epochs", type=int, nargs="+", default=[2, 10, 30])
    parser.add_argument("--windows", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    run(parser.parse_args())
