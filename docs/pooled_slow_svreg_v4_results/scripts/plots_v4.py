"""Figures for POOLED_SLOW_SVREG_V4_RESULTS.md.
Usage: python plots_v4.py <v4 data dir> <v3 data dir> <fig dir>
Reads hist_v4.json and eval_analysis.json (v3 + v4) from the v4 data dir, and hist_v3_merged.json,
eval_analysis.json (v2, VICReg) and spectra.npz from the v3 data dir."""
import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D4, D3, F = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'figure.dpi': 150})
C = {'vicreg': '#f47230', 'v2': '#9c9c9c', 'v3': '#257de0', 'v4': '#2a9d6f'}
LAB = {'vicreg': 'VICReg', 'v2': 'Pooled Slow SVReg v2', 'v3': 'v3 (band 0.7-1.5)', 'v4': 'v4 (band 0.8-1.3)'}
TXT = '#333333'
e4 = json.load(open(f'{D4}/eval_analysis.json')); e3 = json.load(open(f'{D3}/eval_analysis.json'))
res = {'vicreg': e3['vicreg'], 'v2': e3['v2'], 'v3': e4['v3'], 'v4': e4['v4']}
names = list(res)
# Fig 1: val and test MSE, linear and kNN
fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharey='row')
for i, split in enumerate(('val', 'test')):
    for j, (key, nm) in enumerate([('lin', 'Linear (ridge)'), ('knn', 'kNN')]):
        axx = ax[i, j]; x = np.arange(3); w = 0.8 / len(names)
        for q, n in enumerate(names):
            t = res[n][split]; vals = t[key] + [t[key + '_mean']]
            bars = axx.bar(x + (q - (len(names) - 1) / 2) * w, vals, w - 0.02, color=C[n], label=LAB[n])
            for b, v in zip(bars, vals): axx.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.3f}', ha='center', fontsize=6, color=TXT)
        axx.set_xticks(x, ['α (alpha)', 'ζ (zeta)', 'mean']); axx.grid(axis='x', visible=False)
        axx.set_title(f'{nm}, {split} MSE', loc='left', fontsize=10)
    ax[i, 0].set_ylabel(f'{split} MSE (z-scored labels)')
ax[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle('score.py protocol (lower is better)', x=0.01, ha='left'); fig.tight_layout(); fig.savefig(f'{F}/fig1_val_test_mse.png'); plt.close()
# Fig 2: training monitors per epoch, v3 vs v4
def split(h): return [x for x in h if 'train/loss' in x], [x for x in h if 'val/loss' in x]
H = {'v3': split(json.load(open(f'{D3}/hist_v3_merged.json'))), 'v4': split(json.load(open(f'{D4}/hist_v4.json')))}
def em(tr, k): return [np.mean([x['train/' + k] for x in tr if x['train/epoch'] == e and 'train/' + k in x]) for e in range(30)]
keys = [('rankme_queue', 'RankMe of pooled rows (train)'), ('top_eig_share', 'Top-direction share (train)'), ('band_glob', 'band_glob (train, unweighted)'),
        ('band_slow', 'band_slow (train, unweighted)'), ('repr_loss', 'Prediction loss (train)'), ('slow_loss', 'Slowness ratio (train)')]
fig, ax = plt.subplots(2, 3, figsize=(13, 6.5)); ep = np.arange(30)
for axx, (k, t) in zip(ax.flat, keys):
    for n in ('v3', 'v4'):
        y = em(H[n][0], k); y = y[1:] if k in ('rankme_queue',) else y; xx = ep[1:] if k in ('rankme_queue',) else ep
        axx.plot(xx, y, color=C[n], label=LAB[n], marker='o', ms=2)
    if k in ('band_glob', 'band_slow', 'repr_loss', 'slow_loss'): axx.set_yscale('log')
    axx.set_title(t, loc='left', fontsize=10); axx.set_xlabel('epoch')
ax[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle('Training monitors, epoch means (RankMe from epoch 1; epoch 0 includes random initialisation)', x=0.01, ha='left', fontsize=10)
fig.tight_layout(); fig.savefig(f'{F}/fig2_training_monitors.png'); plt.close()
# Fig 3: val loss per epoch
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for n in ('v3', 'v4'):
    va = H[n][1]; ax[0].plot(ep, [x['val/loss'] for x in va], color=C[n], label=LAB[n], marker='o', ms=2)
    ax[1].plot(ep, [x['val/repr_loss'] for x in va], color=C[n], label=LAB[n], marker='o', ms=2)
ax[0].set_title('Val total loss', loc='left', fontsize=10); ax[1].set_title('Val prediction loss', loc='left', fontsize=10); ax[1].set_yscale('log')
for a in ax: a.set_xlabel('epoch')
ax[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(f'{F}/fig3_val_loss.png'); plt.close()
# Fig 4: spectrum
sp = dict(np.load(f'{D3}/spectra.npz')); sp4 = dict(np.load(f'{D4}/spectra.npz')); sp['v3'] = sp4['v3']; sp['v4'] = sp4['v4']
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for n in names:
    p = sp[n] / sp[n].sum(); k = np.arange(1, len(p) + 1)
    ax[0].semilogy(k, p, color=C[n], marker='o', ms=2, label=LAB[n]); ax[1].plot(k, np.cumsum(p), color=C[n], label=LAB[n])
ax[0].set_xlabel('principal component'); ax[0].set_ylabel('fraction of variance (log)'); ax[0].set_title('Eigenvalue spectrum, pooled train features', loc='left', fontsize=10)
ax[0].set_xlim(0, 40)
ax[1].set_xscale('log'); ax[1].axhline(0.99, color='#bbbbbb', lw=1); ax[1].set_xlabel('number of components'); ax[1].set_ylabel('cumulative variance')
ax[1].set_title('Cumulative explained variance', loc='left', fontsize=10); ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{F}/fig4_feature_spectrum.png'); plt.close()
print('ok')
