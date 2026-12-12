"""Paired trajectory bootstrap of the v4 - v3 score.py MSE difference (val and test), seed 42.
Fits the score.py models with the selected settings (ridge lambda 0.001; kNN k 10 for v3, 5 for v4)
on train, then resamples whole val/test trajectories 5000 times.
Usage: python bootstrap_v3_v4.py <score.py> <v3 score npz> <v4 score npz>"""
import sys, numpy as np, importlib.util
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
spec = importlib.util.spec_from_file_location('score', sys.argv[1]); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
P = {'v3': (sys.argv[2], 10), 'v4': (sys.argv[3], 5)}
err, ids = {}, {}
for n, (f, k) in P.items():
    d = np.load(f, allow_pickle=True)
    X = S.standardize({s: d[f'X_{s}'].astype(np.float64) for s in S.SPLITS}); y = S.standardize({s: d[f'y_{s}'] for s in S.SPLITS})
    for s in ('val', 'test'):
        ids[s] = np.array([str(i).rsplit(':', 1)[0] for i in d[f'ids_{s}']])
        for m, mod in [('lin', Ridge(alpha=1e-3)), ('knn', KNeighborsRegressor(n_neighbors=k))]:
            err[(n, s, m)] = (mod.fit(X['train'], y['train']).predict(X[s]) - y[s]) ** 2
rng = np.random.default_rng(42)
for s in ('val', 'test'):
    u = np.unique(ids[s]); idx = [np.where(ids[s] == t)[0] for t in u]
    for m in ('lin', 'knn'):
        a = err[('v3', s, m)].mean(1); b = err[('v4', s, m)].mean(1); bs = []
        for _ in range(5000):
            ii = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))]); bs.append(b[ii].mean() - a[ii].mean())
        bs = np.array(bs); wins = sum(b[i].mean() < a[i].mean() for i in idx)
        print(f'{s} {m}: v3 {a.mean():.4f} v4 {b.mean():.4f} diff {b.mean()-a.mean():+.4f} 95% CI [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}] '
              f'P(v4 better) {(bs<0).mean():.2f}; v4 better on {wins} of {len(u)} trajectories')
