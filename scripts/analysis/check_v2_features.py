"""CPU checks on saved pooled features before the Pooled Slow SVReg v3 run.

Reads <feat_dir>/{train,val}.npz written by scripts/eval/eval_probe.py
(keys: feats (N, D), labels (N, 2) raw alpha/zeta, traj (N,), t0 (N,)) and answers:

  1. Where does zeta live?   Ridge on the top-k principal components only vs on the
                             components after the top k.
  2. Is the slow block low-rank?  Effective rank (RankMe) of the last `--num_slow`
                             channels, and how much alpha / zeta each of its top
                             directions explains on its own.
  3. Would lifting small directions help kNN?  kNN on the standard features vs on
                             PCA-whitened top-m components.
  Per-direction table:       variance share, between-trajectory share and single-direction
                             val R^2 for alpha and zeta of each of the top principal components.

Protocol follows score.py where it applies: features standardised with train statistics,
labels z-scored with train statistics, ridge lambda and kNN k chosen on VAL. Test is never
read. numpy only, no GPU. Seed 42 for the one random step (none at present; kept for safety).

Usage:
    python check_v2_features.py <feat_dir> [--num_slow 16] [--out checks.json]
Compare against VICReg by running it a second time on the VICReg feature folder.
"""
import argparse
import json
from pathlib import Path

import numpy as np

LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]   # score.py grid
KS = [5, 10, 20, 50]                               # score.py grid
TARGETS = ("alpha", "zeta")


def load(feat_dir, split):
    d = np.load(Path(feat_dir) / f"{split}.npz")
    return d["feats"].astype(np.float64), d["labels"].astype(np.float64), d["traj"]


def rankme(x):
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def ridge_val(Xtr, ytr, Xva, yva):
    """Ridge with intercept, lambda picked on val. Returns (per-target val MSE, lambda)."""
    mx, my = Xtr.mean(0), ytr.mean(0)
    A, b = Xtr - mx, ytr - my
    G, c = A.T @ A, A.T @ b
    best = None
    for lam in LAMBDAS:
        w = np.linalg.solve(G + lam * np.eye(G.shape[0]), c)
        mse = (((Xva - mx) @ w + my - yva) ** 2).mean(0)
        if best is None or mse.mean() < best[0].mean():
            best = (mse, lam)
    return best


def knn_val(Xtr, ytr, Xva, yva):
    """Uniform Euclidean kNN, k picked on val. Returns (per-target val MSE, k)."""
    d2 = (Xva ** 2).sum(1)[:, None] - 2 * Xva @ Xtr.T + (Xtr ** 2).sum(1)[None]
    order = np.argsort(d2, axis=1)[:, :max(KS)]
    best = None
    for k in KS:
        pred = ytr[order[:, :k]].mean(1)
        mse = ((pred - yva) ** 2).mean(0)
        if best is None or mse.mean() < best[0].mean():
            best = (mse, k)
    return best


def r2_single(ztr, ytr, zva, yva):
    """Val R^2 of a 1-D least-squares fit per target (labels already z-scored)."""
    out = []
    for j in range(ytr.shape[1]):
        coef = np.polyfit(ztr, ytr[:, j], 1)
        pred = np.polyval(coef, zva)
        out.append(float(1 - ((pred - yva[:, j]) ** 2).mean() / yva[:, j].var()))
    return out


def between_share(z, traj):
    tot = z.var()
    if tot == 0:
        return float("nan")
    within = np.mean([z[traj == t].var() for t in np.unique(traj)])
    return float(1 - within / tot)


def fmt(mse):
    return {"alpha": round(float(mse[0]), 4), "zeta": round(float(mse[1]), 4), "mean": round(float(mse.mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--num_slow", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    np.random.seed(42)

    Xtr, Ytr, Ttr = load(args.feat_dir, "train")
    Xva, Yva, _ = load(args.feat_dir, "val")
    D = Xtr.shape[1]

    # score.py-style standardisation (train statistics)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd
    ymu, ysd = Ytr.mean(0), Ytr.std(0)
    ytr, yva = (Ytr - ymu) / ysd, (Yva - ymu) / ysd

    # PCA of the standardised train features (what the probes see)
    ev, V = np.linalg.eigh(np.cov(Ztr, rowvar=False))
    ev, V = ev[::-1].clip(min=0), V[:, ::-1]
    Ptr, Pva = Ztr @ V, Zva @ V
    res = {"feat_dir": str(args.feat_dir), "n_train": len(Xtr), "n_val": len(Xva), "dim": D,
           "rankme_raw": rankme(Xtr), "rankme_standardised": rankme(Ztr),
           "cond_standardised": float(ev[0] / max(ev[-1], 1e-30))}

    full, lam = ridge_val(Ztr, ytr, Zva, yva)
    res["ridge_all"] = {**fmt(full), "lambda": lam}
    print(f"[{args.feat_dir}] D={D} RankMe raw {res['rankme_raw']:.1f}, standardised {res['rankme_standardised']:.1f}, "
          f"cond {res['cond_standardised']:.2e}")
    print(f"ridge, all {D} dims             val {fmt(full)}  lambda {lam}")

    # 1. Where does zeta live? Done in two bases: PCs of the standardised features (what
    # score.py's probes see) and PCs of the raw features (what RankMe and the loss see).
    evr, Vr = np.linalg.eigh(np.cov(Xtr, rowvar=False))
    evr, Vr = evr[::-1].clip(min=0), Vr[:, ::-1]
    bases = {"standardised": (Ptr, Pva, ev),
             "raw": ((Xtr - mu) @ Vr, (Xva - mu) @ Vr, evr)}
    for name, (Btr, Bva, e) in bases.items():
        res[f"ridge_top_k_{name}"], res[f"ridge_after_k_{name}"], res[f"per_pc_{name}"] = {}, {}, []
        print(f"--- {name} PCs ---")
        for k in [1, 2, 4, 8, 16, 32]:
            if k >= D:
                continue
            m, l = ridge_val(Btr[:, :k], ytr, Bva[:, :k], yva)
            res[f"ridge_top_k_{name}"][k] = {**fmt(m), "lambda": l}
            m2, l2 = ridge_val(Btr[:, k:], ytr, Bva[:, k:], yva)
            res[f"ridge_after_k_{name}"][k] = {**fmt(m2), "lambda": l2}
            print(f"check 1  top {k:2d} PCs only  val {fmt(m)} lam {l:<6} | PCs {k + 1}..{D} only  val {fmt(m2)} lam {l2}")
        print("per-PC  idx  var_share  between_traj  R2_alpha  R2_zeta")
        for i in range(min(16, D)):
            r2a, r2z = r2_single(Btr[:, i], ytr, Bva[:, i], yva)
            row = {"pc": i + 1, "var_share": float(e[i] / e.sum()), "between_traj": between_share(Btr[:, i], Ttr),
                   "r2_alpha": r2a, "r2_zeta": r2z}
            res[f"per_pc_{name}"].append(row)
            print(f"        {i + 1:3d}  {row['var_share']:.2e}  {row['between_traj']:.3f}        {r2a:+.3f}    {r2z:+.3f}")

    # 2. Slow block rank and what its top directions encode (raw, unstandardised features)
    ns = args.num_slow
    if 0 < ns < D:
        S_tr, S_va = Xtr[:, -ns:], Xva[:, -ns:]
        evs, Vs = np.linalg.eigh(np.cov(S_tr, rowvar=False))
        evs, Vs = evs[::-1].clip(min=0), Vs[:, ::-1]
        res["slow_block"] = {"num_slow": ns, "rankme": rankme(S_tr), "rankme_rest": rankme(Xtr[:, :-ns]),
                             "eig_share": (evs / evs.sum()).tolist(), "top_dirs": []}
        print(f"check 2  slow block (last {ns}) RankMe {res['slow_block']['rankme']:.2f} "
              f"(other {D - ns}: {res['slow_block']['rankme_rest']:.2f}); eigen shares "
              + " ".join(f"{v:.3f}" for v in (evs / evs.sum())[:6]))
        sm = S_tr.mean(0)
        for i in range(min(6, ns)):
            ztr, zva = (S_tr - sm) @ Vs[:, i], (S_va - sm) @ Vs[:, i]
            r2a, r2z = r2_single(ztr, ytr, zva, yva)
            res["slow_block"]["top_dirs"].append({"dir": i + 1, "r2_alpha": r2a, "r2_zeta": r2z,
                                                  "between_traj": between_share(ztr, Ttr)})
            print(f"         slow dir {i + 1}: R2 alpha {r2a:+.3f}  R2 zeta {r2z:+.3f}  between_traj {between_share(ztr, Ttr):.3f}")
        m, l = ridge_val((S_tr - S_tr.mean(0)) / S_tr.std(0).clip(1e-12), ytr,
                         (S_va - S_tr.mean(0)) / S_tr.std(0).clip(1e-12), yva)
        res["slow_block"]["ridge"] = {**fmt(m), "lambda": l}
        print(f"         ridge on slow block only  val {fmt(m)} lam {l}")

    # 3. kNN on standard vs PCA-whitened features
    m, k = knn_val(Ztr, ytr, Zva, yva)
    res["knn_standard"] = {**fmt(m), "k": k}
    print(f"check 3  kNN standardised (score.py)   val {fmt(m)} k {k}")
    res["knn_whitened"] = {}
    for mm in [4, 8, 16, 32]:
        if mm > D:
            continue
        W = Ptr[:, :mm] / np.sqrt(ev[:mm]).clip(1e-12)
        Wv = Pva[:, :mm] / np.sqrt(ev[:mm]).clip(1e-12)
        m, k = knn_val(W, ytr, Wv, yva)
        res["knn_whitened"][mm] = {**fmt(m), "k": k}
        print(f"         kNN whitened top {mm:2d} PCs      val {fmt(m)} k {k}")

    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
