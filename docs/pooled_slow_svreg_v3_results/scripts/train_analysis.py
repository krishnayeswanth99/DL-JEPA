"""Training-side analysis for POOLED_SLOW_SVREG_V3_RESULTS.md.

Merges the two offline W&B segments of the v3 run (job 64877: epochs 0-8 plus a partial epoch 9
that was lost at preemption; job 69680: resumed at epoch 9 from last.pt) and prints the tables used
in the report. v2 history is printed alongside for comparison.

Usage: python train_analysis.py <data_dir>   (expects hist_seg1/2.json, stats_seg1/2.json, hist_v2.json)
Writes <data_dir>/hist_v3_merged.json and <data_dir>/train_summary.json.
"""
import json, sys, numpy as np

D = sys.argv[1].rstrip('/\\') + '/'
L = lambda n: json.load(open(D + n))
s1, s2, hv2 = L('hist_seg1.json'), L('hist_seg2.json'), L('hist_v2.json')
st1, st2 = L('stats_seg1.json'), L('stats_seg2.json')

# Segment 1 rows after the last checkpoint (epoch 9 train logs) were redone in segment 2: drop them.
keep1 = [x for x in s1 if ('train/epoch' in x and x['train/epoch'] < 9) or ('val/epoch' in x and x['val/epoch'] < 9)
         or ('gpu/epoch' in x and x['gpu/epoch'] < 9)]
lost = [x for x in s1 if 'train/epoch' in x and x['train/epoch'] >= 9]
h = keep1 + s2
json.dump(h, open(D + 'hist_v3_merged.json', 'w'))

def split(hh):
    tr = [x for x in hh if 'train/loss' in x]; va = [x for x in hh if 'val/loss' in x]
    return tr, va
tr3, va3 = split(h); tr2, va2 = split(hv2)
print(f'v3 merged: {len(tr3)} train logs, {len(va3)} val logs; dropped {len(lost)} train logs of the lost partial epoch 9')
assert [x['val/epoch'] for x in va3] == list(range(30))

KEYS = ['loss', 'repr_loss', 'svreg_tok', 'svreg_glob', 'slow_loss', 'band_glob', 'band_slow', 'pooled_std',
        'tok_between_std', 'rankme_queue', 'top_eig_share', 'glob_rows']
def ep_mean(tr, k, e):
    v = [x['train/' + k] for x in tr if x['train/epoch'] == e and 'train/' + k in x]
    return float(np.mean(v)) if v else None
def ep_last(tr, k, e):
    v = [x['train/' + k] for x in tr if x['train/epoch'] == e and 'train/' + k in x]
    return float(v[-1]) if v else None

out = {'v3': {}, 'v2': {}}
for name, tr, va in [('v3', tr3, va3), ('v2', tr2, va2)]:
    keys = [k for k in KEYS if 'train/' + k in tr[0]]
    out[name]['train_epoch_mean'] = {k: [ep_mean(tr, k, e) for e in range(30)] for k in keys}
    out[name]['val'] = {k: [x.get('val/' + k) for x in va] for k in keys}
    out[name]['train_first'] = {k: tr[0]['train/' + k] for k in keys}
    out[name]['train_last'] = {k: tr[-1]['train/' + k] for k in keys}

def fmt(v, n=4):
    return '' if v is None else (f'{v:.{n}f}' if abs(v) < 10 else f'{v:.1f}')

print('\n== v3 start / end (train first log, train last log, val ep0, val min (ep), val ep29)')
for k in KEYS:
    vv = out['v3']['val'][k]; i = int(np.argmin(vv))
    print(f"{k:16s} {fmt(out['v3']['train_first'][k])} {fmt(out['v3']['train_last'][k])} {fmt(vv[0])} {fmt(vv[i])} (ep {i}) {fmt(vv[-1])}")

print('\n== v3 per-epoch (train = mean of logs in epoch; val = end of epoch)')
cols = ['loss', 'repr_loss', 'svreg_tok', 'svreg_glob', 'slow_loss', 'band_glob', 'band_slow', 'pooled_std', 'rankme_queue', 'top_eig_share']
print('ep | ' + ' | '.join('tr ' + c for c in cols) + ' | ' + ' | '.join('va ' + c for c in cols + ['tok_between_std']))
for e in range(30):
    t = [fmt(out['v3']['train_epoch_mean'][c][e]) for c in cols]
    v = [fmt(out['v3']['val'][c][e]) for c in cols + ['tok_between_std']]
    print(f'{e} | ' + ' | '.join(t) + ' | ' + ' | '.join(v))

print('\n== v2 vs v3 at matching epochs (train epoch mean / val)')
for k in ['repr_loss', 'svreg_tok', 'svreg_glob', 'slow_loss', 'pooled_std', 'tok_between_std', 'loss']:
    for e in [0, 1, 5, 10, 20, 29]:
        print(f"{k:15s} ep{e:2d}  train v2 {fmt(out['v2']['train_epoch_mean'][k][e])} v3 {fmt(out['v3']['train_epoch_mean'][k][e])}"
              f"   val v2 {fmt(out['v2']['val'][k][e])} v3 {fmt(out['v3']['val'][k][e])}")

# Weighted decomposition of the final losses (weights from the config)
W = {'repr_loss': 2, 'svreg_tok': 10, 'svreg_glob': 10, 'slow_loss': 0.5, 'band_glob': 5, 'band_slow': 5}
for nm, src in [('train last log', out['v3']['train_last']), ('val ep29', {k: out['v3']['val'][k][-1] for k in W | {'loss': 0}})]:
    parts = {k: W[k] * src[k] for k in W}
    print(f'\n{nm}: weighted', {k: round(v, 4) for k, v in parts.items()}, 'sum', round(sum(parts.values()), 4), 'logged', round(src['loss'], 4))
v29 = {k: out['v3']['val'][k][-1] for k in W}; v29v2 = {k: out['v2']['val'][k][-1] for k in W if k in out['v2']['val']}
print('val ep29 weighted v2 vs v3:', {k: (round(W[k] * v29v2.get(k, 0), 3), round(W[k] * v29[k], 3)) for k in W})

# rankme / top share trajectory
print('\n== rankme_queue / top_eig_share by epoch (train mean, val)')
for e in [0, 1, 2, 3, 5, 8, 10, 15, 20, 25, 29]:
    print(e, fmt(out['v3']['train_epoch_mean']['rankme_queue'][e], 2), fmt(out['v3']['val']['rankme_queue'][e], 2),
          fmt(out['v3']['train_epoch_mean']['top_eig_share'][e], 3), fmt(out['v3']['val']['top_eig_share'][e], 3))
rq = np.array([x['train/rankme_queue'] for x in tr3 if x.get('train/glob_rows', 0) >= 32])
ts = np.array([x['train/top_eig_share'] for x in tr3 if x.get('train/glob_rows', 0) >= 32])
print('train rankme_queue over run (rows>=32): min %.2f max %.2f last-5-epoch mean %.2f' % (rq.min(), rq.max(), rq[-85:].mean()))
print('train top_eig_share: min %.3f max %.3f last-5-epoch mean %.3f' % (ts.min(), ts.max(), ts[-85:].mean()))

# Compute
def stats_summary(st):
    pw = np.array([x['gpu.0.powerWatts'] for x in st if 'gpu.0.powerWatts' in x])
    ut = np.array([x['gpu.0.gpu'] for x in st if 'gpu.0.gpu' in x])
    mem = np.array([x['gpu.0.memoryAllocatedBytes'] for x in st if 'gpu.0.memoryAllocatedBytes' in x])
    rss = np.array([x['proc.memory.rssMB'] for x in st if 'proc.memory.rssMB' in x])
    en = [x['gpu.0.energyJoules'] for x in st if 'gpu.0.energyJoules' in x]
    return dict(n=len(st), power_med=float(np.median(pw)), util_med=float(np.median(ut)), mem_max_gb=float(mem.max() / 1e9),
                rss_med_gb=float(np.median(rss) / 1e3), rss_max_gb=float(rss.max() / 1e3), energy_MJ=float(max(en) / 1e6) if en else None)
c1, c2 = stats_summary(st1), stats_summary(st2)
print('\n== system stats seg1', c1, '\n   seg2', c2)
rt1 = max(x['_timestamp'] for x in s1) - min(x['_timestamp'] for x in s1); rt2 = max(x.get('_runtime', 0) for x in s2)
gh = [x for x in h if 'gpu/hours' in x]
m100 = np.array([x['train/mins_per_100_steps'] for x in h if 'train/mins_per_100_steps' in x])
print('runtime seg1 %.0f s, seg2 %.0f s, total %.0f s (%.2f h)' % (rt1, rt2, rt1 + rt2, (rt1 + rt2) / 3600))
print('gpu/hours final %.3f; per epoch %.3f h' % (gh[-1]['gpu/hours'], gh[-1]['gpu/hours'] / 30))
print('mins_per_100_steps mean %.3f range %.3f-%.3f' % (m100.mean(), m100.min(), m100.max()))
pk = max(x['gpu/peak_mem_gb'] for x in gh); print('peak_mem_gb', pk)
m2 = np.array([x['train/mins_per_100_steps'] for x in hv2 if 'train/mins_per_100_steps' in x]); print('v2 mins_per_100 mean %.3f' % m2.mean())
out['compute'] = dict(seg1=c1, seg2=c2, runtime_s=[rt1, rt2], gpu_hours=gh[-1]['gpu/hours'], mins100=float(m100.mean()), peak_mem_gb=pk,
                      lost_partial_epoch_logs=len(lost))
json.dump(out, open(D + 'train_summary.json', 'w'), indent=1)
