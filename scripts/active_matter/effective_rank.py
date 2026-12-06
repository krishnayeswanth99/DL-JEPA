"""How many of the embedding dimensions are actually used? (partial-collapse check)

Usage:
    python scripts/active_matter/effective_rank.py run1.npz [run2.npz ...]

Reads X_train from each .npz written by export_embeddings.py and reports:
  eff. rank  exp(entropy of the normalised eigenvalues); = d if every direction has equal variance
  PR         participation ratio (sum λ)^2 / sum λ^2; a stricter count of the dominant directions
  90% / 99%  number of directions needed to explain 90% / 99% of the variance
  dead       dimensions whose std is < 1% of the median std
"""

import sys

import numpy as np

print(f"{'file':40s} {'d':>4s} {'eff.rank':>9s} {'PR':>7s} {'90%':>5s} {'99%':>5s} {'dead':>5s}")
for path in sys.argv[1:]:
    X = np.load(path)["X_train"].astype(np.float64)
    X = X - X.mean(0)
    lam = np.linalg.svd(X, compute_uv=False) ** 2   # variance along each principal direction
    p = lam / lam.sum()
    eff_rank = np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
    pr = lam.sum() ** 2 / (lam ** 2).sum()
    cum = np.cumsum(p)
    n90, n99 = np.searchsorted(cum, 0.90) + 1, np.searchsorted(cum, 0.99) + 1
    std = X.std(0)
    dead = int((std < 0.01 * np.median(std)).sum())
    print(f"{path.split('/')[-1]:40s} {X.shape[1]:4d} {eff_rank:9.1f} {pr:7.1f} {n90:5d} {n99:5d} {dead:5d}")
    print("   top-10 variance share:", np.round(p[:10], 3))
