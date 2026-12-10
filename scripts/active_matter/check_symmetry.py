"""Check the channel/sign rules of active_matter_d4 on real data, using physics the data must satisfy.

E is the strain rate of u: E = (grad u + grad u^T) / 2. If the channel order, the axis convention (x along H)
and the sign rules in active_matter_d4 are right, that relation holds equally well before and after every one of
the 8 transforms. A wrong rule shows up as a much larger residual for the affected transforms.

    python scripts/active_matter/check_symmetry.py /path/to/active_matter/data/train/<file>.hdf5
"""
import sys
import h5py
import numpy as np
import torch

from physics_jepa.model import active_matter_d4

path = sys.argv[1]
chans = []
with h5py.File(path, "r") as f:
    for group in ["t0_fields", "t1_fields", "t2_fields"]:   # same order as the loader
        for name, ds in f[group].items():
            a = ds[0, 40]                                      # trajectory 0, frame 40: (H, W, *comp)
            chans.append(a.reshape(a.shape[0], a.shape[1], -1))
            print(f"{group}/{name}: component shape {ds.shape[4:]}")
x = torch.from_numpy(np.concatenate(chans, -1)).permute(2, 0, 1)[None, :, None].double()   # (1, 11, 1, H, W)
assert x.shape[1] == 11, x.shape

def grad(f, dim):   # periodic central difference; grid spacing cancels in the ratio below up to one scale
    return (f.roll(-1, dim) - f.roll(1, dim)) / 2

def residual(x):
    ux, uy = x[0, 1, 0], x[0, 2, 0]
    sym_grad = torch.stack([grad(ux, 0), (grad(ux, 1) + grad(uy, 0)) / 2,
                            (grad(ux, 1) + grad(uy, 0)) / 2, grad(uy, 1)])
    E = x[0, 7:11, 0]
    scale = (E * sym_grad).sum() / (sym_grad * sym_grad).sum()   # absorbs grid spacing
    return ((E - scale * sym_grad).norm() / E.norm()).item(), scale.item()

names = ["identity", "transpose", "flip x", "transpose+flip x", "flip y", "transpose+flip y",
         "flip x+y", "transpose+flip x+y"]
print(f"\n{'transform':22s} residual  scale")
for g in range(8):
    r, s = residual(active_matter_d4(x, g))
    print(f"{names[g]:22s} {r:8.4f}  {s:.4f}")
print("\nPass: all residuals small and nearly equal (and the same scale). A wrong rule gives a residual near 1 or more.")
