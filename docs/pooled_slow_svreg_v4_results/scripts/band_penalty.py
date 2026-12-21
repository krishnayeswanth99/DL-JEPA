"""Relative-band penalty of saved pooled features at a given range (same formula as relative_band in
physics_jepa/pooled_slow_svreg.py), on random batches of 272 rows and 512 random directions, seed 42.
Also prints the penalty for k equal-sized directions (r^2 ~ chi2_k / k).
Usage: python band_penalty.py <features dir with train.npz> [more dirs ...]"""
import sys, numpy as np
rng = np.random.default_rng(42)
def band(f, lo, hi, nb=50, rows=272, nd=512):
    pen, inside = [], []
    for _ in range(nb):
        P = f[rng.choice(len(f), rows, replace=False)]; P = P - P.mean(0); D = P.shape[1]
        avg = np.sqrt((P ** 2).sum() / (len(P) - 1) / D)
        u = rng.standard_normal((D, nd)); u /= np.linalg.norm(u, axis=0)
        r = (P @ u).std(0, ddof=1) / avg
        pen.append(np.mean(np.maximum(lo - r, 0) ** 2 + np.maximum(r - hi, 0) ** 2)); inside.append(np.mean((r >= lo) & (r <= hi)))
    return np.mean(pen), np.mean(inside)
for d in sys.argv[1:]:
    f = np.load(d + '/train.npz')['feats'].astype(np.float64)
    for lo, hi in [(0.7, 1.5), (0.8, 1.3)]:
        p, i = band(f, lo, hi); ps, _ = band(f[:, -32:], lo, hi)
        print(f'{d}  [{lo}, {hi}]  all-128 {p:.4f} (inside {i:.2f})  slow-32 {ps:.4f}')
for lo, hi in [(0.7, 1.5), (0.8, 1.3)]:
    out = []
    for k in [4, 6, 8, 11, 16, 24, 32]:
        r = np.sqrt(rng.chisquare(k, 200000) / k); out.append(f'k={k}: {np.mean(np.maximum(lo-r,0)**2+np.maximum(r-hi,0)**2):.4f} ({np.mean((r>=lo)&(r<=hi)):.2f})')
    print(f'[{lo}, {hi}] equal directions: ' + '  '.join(out))
