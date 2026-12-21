"""Eval-side analysis for POOLED_SLOW_SVREG_V3_RESULTS.md (run after the cluster eval).

Reads the eval feature folders ({train,val,test}.npz with feats/labels/traj/t0, as written by
eval_probe.py extract) of v3, v2 and VICReg, and the score.py .npz of each run, then:
  * reproduces the score.py probes (val + test, full val grids) with the unmodified score.py functions
  * feature diagnostics: RankMe, PCs for 90/99%, top-1 share, condition number, between-trajectory
    share (all dims, slow block, rest), consecutive-vs-random spread
  * slow-block check: RankMe of the slow block and alpha/zeta R^2 of its top direction (val)
  * figures: test MSE bars (3 runs), eigen spectrum (3 runs)
numpy + scikit-learn + matplotlib only, CPU, about a minute. Seed 42.

Usage:
  python eval_analysis.py --score Z:/DSGA-1008/score.py --out <data_dir> --figs <fig_dir> \
      --run v3   <v3 features dir>     <v3 score npz>     32 \
      --run v2   <v2 features dir>     <v2 score npz>     16 \
      --run vicreg <vicreg features dir> <vicreg score npz, or - to use the feature folder> 16
"""
import argparse, importlib.util, json, numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

ap = argparse.ArgumentParser()
ap.add_argument('--score', required=True); ap.add_argument('--out', required=True); ap.add_argument('--figs', required=True)
ap.add_argument('--run', nargs=4, action='append', metavar=('NAME', 'FEATS', 'NPZ', 'NUM_SLOW'), required=True)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location('score', a.score); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
rng = np.random.default_rng(42)

def ent(p): p = p[p > 0]; p = p / p.sum(); return float(np.exp(-(p * np.log(p)).sum()))
def r2_1d(x_tr, y_tr, x_va, y_va):
    out = []
    for j in range(y_tr.shape[1]):
        c = np.polyfit(x_tr, y_tr[:, j], 1); pr = np.polyval(c, x_va)
        out.append(float(1 - ((y_va[:, j] - pr) ** 2).mean() / y_va[:, j].var()))
    return out

res, spectra = {}, {}
for name, fdir, npz, ns in a.run:
    ns = int(ns); r = {}
    # score.py protocol on the exported file (no id check; the receipt comes from score.py itself)
    if npz == '-':  # no score.py file: same rows from the feature folders (all splits, stride 1)
        fe = {s: np.load(f'{fdir}/{s}.npz') for s in S.SPLITS}
        X = S.standardize({s: fe[s]['feats'].astype(np.float64) for s in S.SPLITS}); y = S.standardize({s: fe[s]['labels'] for s in S.SPLITS})
    else:
        d = np.load(npz)
        X = S.standardize({s: d[f'X_{s}'].astype(np.float64) for s in S.SPLITS}); y = S.standardize({s: d[f'y_{s}'] for s in S.SPLITS})
    for split in ('val', 'test'):
        lam, lin = S.probe(lambda p: Ridge(alpha=p), S.PENALTIES, X, y, split)
        k, knn = S.probe(lambda k: KNeighborsRegressor(n_neighbors=k), S.NEIGHBOURS, X, y, split)
        r[split] = dict(lam=lam, lin=lin.tolist(), lin_mean=float(lin.mean()), k=k, knn=knn.tolist(), knn_mean=float(knn.mean()))
    r['ridge_grid_val'] = {str(p): float(S.mse(Ridge(alpha=p).fit(X['train'], y['train']), X['val'], y['val']).mean()) for p in S.PENALTIES}
    r['knn_grid_val'] = {str(k): float(S.mse(KNeighborsRegressor(n_neighbors=k).fit(X['train'], y['train']), X['val'], y['val']).mean()) for k in S.NEIGHBOURS}
    # feature diagnostics on the eval feature folders
    for s in ('train', 'val', 'test'):
        e = np.load(f'{fdir}/{s}.npz'); f = e['feats'].astype(np.float64); tr = e['traj']; t0 = e['t0']
        fc = f - f.mean(0); sv = np.linalg.svd(fc, compute_uv=False); ev = sv ** 2 / (len(f) - 1); p = ev / ev.sum(); cum = np.cumsum(p)
        sd = f.std(0); z = fc / np.where(sd > 0, sd, 1); evz = np.linalg.svd(z, compute_uv=False) ** 2 / (len(f) - 1)
        ids = np.unique(tr)
        def between(g):
            return float(1 - np.mean([g[tr == u].var(0).sum() for u in ids]) / g.var(0).sum())
        loc = []
        for u in ids:
            idx = np.where(tr == u)[0]; idx = idx[np.argsort(t0[idx])]
            for st in range(0, len(idx) - 7, 8): loc.append(f[idx[st:st + 8]].std(0).mean())
        rb = [f[rng.choice(len(f), 8, replace=False)].std(0).mean() for _ in range(2000)]
        D = f.shape[1]; slow = slice(D - ns, D); rest = slice(0, D - ns)
        evs = np.linalg.svd(fc[:, slow], compute_uv=False) ** 2
        r['feat_' + s] = dict(rankme=ent(sv), top1=float(p[0]), top2=float(cum[1]), pc90=int(np.argmax(cum >= .9)) + 1, pc99=int(np.argmax(cum >= .99)) + 1,
                    std_min=float(sd.min()), std_med=float(np.median(sd)), std_max=float(sd.max()), dead=int((sd < 1e-3).sum()),
                    cond_std=float(evz[0] / evz[-1]), between=between(fc), between_slow=between(fc[:, slow]), between_rest=between(fc[:, rest]),
                    slow_rankme=ent(np.sqrt(evs)), slow_top1=float(evs[0] / evs.sum()),
                    consec8_std=float(np.mean(loc)), random8_std=float(np.mean(rb)))
        if s == 'train':
            spectra[name] = ev
            _, _, Vt = np.linalg.svd(fc[:, slow], full_matrices=False); v_slow = Vt[0]; mu_tr = f.mean(0)
            ytr = e['labels']; m_y, s_y = ytr.mean(0), ytr.std(0)
            ftr_slow, ytr_z = fc[:, slow] @ v_slow, (ytr - m_y) / s_y
    ev_ = np.load(f'{fdir}/val.npz'); fva = ev_['feats'].astype(np.float64) - mu_tr
    r['slow_top_dir_r2_val'] = dict(zip(('alpha', 'zeta'), r2_1d(ftr_slow, ytr_z, fva[:, slow] @ v_slow, (ev_['labels'] - m_y) / s_y)))
    res[name] = r
    print(name, json.dumps({k: r[k] for k in ('val', 'test', 'slow_top_dir_r2_val')}))
    print('  feat_train', {k: round(v, 4) if isinstance(v, float) else v for k, v in r['feat_train'].items()})
json.dump(res, open(a.out + '/eval_analysis.json', 'w'), indent=1)
np.savez(a.out + '/spectra.npz', **spectra)

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = {'v3': '#257de0', 'v2': '#9c9c9c', 'vicreg': '#f47230'}; LAB = {'v3': 'Pooled Slow SVReg v3', 'v2': 'Pooled Slow SVReg v2', 'vicreg': 'VICReg'}
TXT = '#333333'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'figure.dpi': 150})
names = [n for n in ('vicreg', 'v2', 'v3') if n in res]
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for axx, key, nm in [(ax[0], 'lin', 'Linear (ridge)'), (ax[1], 'knn', 'kNN (Euclidean, uniform)')]:
    x = np.arange(3); w = 0.8 / len(names)
    for j, n in enumerate(names):
        t = res[n]['test']; vals = t[key] + [t[key + '_mean']]
        bars = axx.bar(x + (j - (len(names) - 1) / 2) * w, vals, w - 0.02, color=C.get(n, '#2a9d6f'), label=LAB.get(n, n))
        for b, v in zip(bars, vals): axx.text(b.get_x() + b.get_width() / 2, v + 0.012, f'{v:.3f}', ha='center', fontsize=7, color=TXT)
    axx.set_xticks(x, ['α (alpha)', 'ζ (zeta)', 'mean']); axx.grid(axis='x', visible=False); axx.set_title(f'{nm}, test MSE', loc='left', fontsize=10)
ax[0].set_ylabel('test MSE (z-scored labels)'); ax[0].legend(frameon=False, fontsize=8)
fig.suptitle('score.py protocol, test split (lower is better)', x=0.01, ha='left'); fig.tight_layout(); fig.savefig(a.figs + '/fig5_test_mse.png'); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for n in names:
    p = spectra[n] / spectra[n].sum(); k = np.arange(1, len(p) + 1)
    ax[0].semilogy(k, p, color=C.get(n), marker='o', ms=2, label=LAB.get(n, n)); ax[1].plot(k, np.cumsum(p), color=C.get(n), label=LAB.get(n, n))
ax[0].set_xlabel('principal component'); ax[0].set_ylabel('fraction of variance (log)'); ax[0].set_title('Eigenvalue spectrum, pooled train features', loc='left', fontsize=10)
ax[1].set_xscale('log'); ax[1].axhline(0.99, color='#bbbbbb', lw=1); ax[1].set_xlabel('number of components'); ax[1].set_ylabel('cumulative variance')
ax[1].set_title('Cumulative explained variance', loc='left', fontsize=10); ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(a.figs + '/fig6_feature_spectrum.png'); plt.close()
print('ok')
