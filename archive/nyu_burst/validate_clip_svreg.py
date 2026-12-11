"""Score SVReg penalties using the frozen feature spectra from step 4 validation."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from train_svreg import svreg_penalty


@torch.inference_mode()
def evaluate(report_path, num_slices, seed):
    report = json.loads(report_path.read_text())
    validation = report["splits"]["val"]
    dimensions = report["dimensions"]
    directions = F.normalize(
        torch.randn(dimensions, num_slices, dtype=torch.float64,
                    generator=torch.Generator().manual_seed(seed)),
        dim=0,
    )
    squared_directions = directions.square()

    print(f"Frozen validation sample: {validation['sample_windows']} clips, "
          f"{num_slices} random projections, seed {seed}.")
    print("Epoch    Spatial SVReg    Added clip SVReg")
    for epoch, metrics in validation["epochs"].items():
        penalties = []
        for source in ("all_positions", "clip_means"):
            spectrum = torch.tensor(metrics[source]["eigenvalues"], dtype=torch.float64)
            if spectrum.shape != (dimensions,) or not torch.isfinite(spectrum).all() or (spectrum < 0).any():
                raise ValueError(f"Invalid {source} spectrum for epoch {epoch}.")
            # Uniform directions have the same distribution in the covariance eigenbasis.
            penalties.append(svreg_penalty(spectrum @ squared_directions).item())
        spatial, clip = penalties
        print(f"{epoch:>5}    {spatial:>13.9f}    {clip:>15.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--slices", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.slices < 1:
        parser.error("slices must be positive")
    evaluate(args.report, args.slices, args.seed)
