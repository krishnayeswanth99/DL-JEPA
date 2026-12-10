"""Training figures for POOLED_SLOW_SVREG_V3_RESULTS.md (v3 with v2 overlaid).
Usage: python plots_train.py <data_dir> <fig_dir> [--no-eval-refs]   (needs hist_v3_merged.json and hist_v2.json)"""
import json, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D, OUT = sys.argv[1].rstrip('/\\') + '/', sys.argv[2]
REFS = '--no-eval-refs' not in sys.argv  # without eval reference lines: fig2 is written as fig2_spectrum_monitors_training_only.png
B, O, G, TXT, GR, P = '#257de0', '#f47230', '#9c9c9c', '#333333', '#e6e6e6', '#2a9d6f'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TXT, 'xtick.color': TXT, 'ytick.color': TXT,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GR, 'grid.linewidth': 0.8,
    'lines.linewidth': 2, 'figure.dpi': 150})

def load(n):
    h = json.load(open(D + n))
    tr = [x for x in h if 'train/loss' in x]; va = [x for x in h if 'val/loss' in x]
    ep = np.array([x['train/epoch'] + (i % 17) * 100 / 1618 for i, x in enumerate(tr)])
    return tr, va, ep, np.array([x['val/epoch'] + 1 for x in va])
tr3, va3, e3, ev3 = load('hist_v3_merged.json'); tr2, va2, e2, ev2 = load('hist_v2.json')
T = lambda tr, k: np.array([x.get('train/' + k, np.nan) for x in tr]); V = lambda va, k: np.array([x.get('val/' + k, np.nan) for x in va])
def title(a, t): a.set_title(t, loc='left', fontsize=10, color=TXT)

# Fig 1: loss terms, v3 train/val with v2 train in grey
fig, ax = plt.subplots(2, 4, figsize=(17, 7))
spec = [('loss', 'Total loss', False), ('repr_loss', 'Prediction (repr) loss, log', True), ('svreg_tok', 'Token floor svreg_tok, log', True),
        ('svreg_glob', 'Pooled floor svreg_glob, log', True), ('slow_loss', 'Slowness ratio slow_loss, log', True),
        ('band_glob', 'v3 band on all 128 dims, log', True), ('band_slow', 'v3 band on slow block (32 dims), log', True),
        ('pooled_std', 'Pooled spread pooled_std', False)]
for a, (k, t, lg) in zip(ax.flat, spec):
    for tr, ep, c, lab, lw in [(tr2, e2, G, 'v2 train', 1.0), (tr3, e3, B, 'v3 train', 1.3)]:
        y = T(tr, k)
        if np.all(np.isnan(y)): continue
        m = (y > 0) if lg else np.isfinite(y)
        a.plot(ep[m], y[m], color=c, lw=lw, label=lab)
    a.plot(ev3, V(va3, k), color=O, marker='o', ms=3.5, label='v3 val (end of epoch)')
    if lg: a.set_yscale('log')
    title(a, t); a.set_xlabel('epoch')
ax[0, 0].legend(frameon=False, fontsize=8, loc='upper right')
for a in ax.flat: a.axvline(9, color='#cccccc', lw=0.8, ls=':')
ax[0, 0].text(9.3, 2.2, 'resumed here (job 69680)', fontsize=7, color=TXT)
fig.suptitle('Pooled Slow SVReg v3: loss terms over 30 epochs (seed 42); v2 train in grey', x=0.01, ha='left', color=TXT)
fig.tight_layout(); fig.savefig(OUT + '/fig1_loss_terms.png'); plt.close()

# Fig 2: spectrum monitors logged by v3 (RankMe of queue, top eigen share)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ok = T(tr3, 'glob_rows') >= 32
a = ax[0]; a.plot(e3[ok], T(tr3, 'rankme_queue')[ok], color=B, lw=1.3, label='train (shuffled, ~270 rows)')
a.plot(ev3, V(va3, 'rankme_queue'), color=O, marker='o', ms=3.5, label='val (unshuffled, ~490 rows)')
if REFS: a.axhline(4.8, color=G, ls='--', lw=1); a.text(6, 3.6, 'v2 eval RankMe 4.8 (all train windows)', fontsize=8, color=TXT)
if REFS: a.axhline(15, color=P, ls=':', lw=1); a.text(6, 15.5, 'STEPS.md success line: eval RankMe > 15', fontsize=8, color=TXT)
a.set_ylim(0, 25); a.set_xlabel('epoch'); title(a, 'RankMe of live + queued pooled rows (clipped at 25)'); a.legend(frameon=False, fontsize=8, loc='upper right')
a = ax[1]; a.plot(e3[ok], T(tr3, 'top_eig_share')[ok], color=B, lw=1.3, label='train')
a.plot(ev3, V(va3, 'top_eig_share'), color=O, marker='o', ms=3.5, label='val')
if REFS: a.axhline(0.77, color=G, ls='--', lw=1); a.text(10, 0.79, 'v2 eval: 0.77 (train features)', fontsize=8, color=TXT)
a.axhline(0.5, color=P, ls=':', lw=1); a.text(10, 0.465, 'STEPS.md healthy line: < 0.5', fontsize=8, color=TXT)
a.set_ylim(0, 0.9); a.set_xlabel('epoch'); title(a, 'Share of pooled variance in the top direction'); a.legend(frameon=False, fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(OUT + ('/fig2_spectrum_monitors.png' if REFS else '/fig2_spectrum_monitors_training_only.png')); plt.close()

# Fig 3: val loss by term, v2 vs v3
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a, va, nm in [(ax[0], va2, 'v2'), (ax[1], va3, 'v3')]:
    for k, w, c, ls in [('svreg_tok', 10, B, '-'), ('slow_loss', 0.5, O, '-'), ('repr_loss', 2, G, '-'), ('svreg_glob', 10, G, '--'),
                        ('band_glob', 5, P, '-'), ('band_slow', 5, P, '--')]:
        y = V(va, k)
        if np.all(np.isnan(y)): continue
        a.plot(np.arange(30), w * y, color=c, ls=ls, marker='o', ms=2.5, label=f'{w:g} x {k}')
    a.plot(np.arange(30), V(va, 'loss'), color=TXT, lw=1, label='total')
    a.set_xlabel('epoch'); title(a, f'{nm}: weighted val loss terms')
ax[0].set_ylabel('weighted contribution to val loss'); ax[1].legend(frameon=False, fontsize=8, loc='center right')
fig.tight_layout(); fig.savefig(OUT + '/fig3_val_loss_by_term.png'); plt.close()

# Fig 4: spread diagnostics, v2 vs v3
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, k, t in [(ax[0], 'pooled_std', 'Pooled spread within a micro-batch'), (ax[1], 'tok_between_std', 'Between-clip token spread')]:
    a.plot(e2, T(tr2, k), color=G, lw=1.0, label='v2 train'); a.plot(e3, T(tr3, k), color=B, lw=1.3, label='v3 train')
    a.plot(ev2, V(va2, k), color=G, marker='s', ms=3, ls='--', lw=1, label='v2 val'); a.plot(ev3, V(va3, k), color=O, marker='o', ms=3.5, label='v3 val')
    a.set_xlabel('epoch'); title(a, t)
ax[0].set_yscale('log'); ax[0].legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(OUT + '/fig4_spread_v2_vs_v3.png'); plt.close()
print('ok')
