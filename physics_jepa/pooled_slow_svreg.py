"""Pooled Slow SVReg anti-collapse loss for the physics JEPA.

    L = sim_coeff * MSE(pred, tgt)
      + lam_tok  * SVReg(token rows of ctx and tgt embeddings, floor gamma_tok)
      + lam_glob * SVReg(mean-pooled ctx and tgt embeddings + queue, floor gamma_glob)
      + beta     * slowness(last `num_slow` channels of pooled ctx vs pooled tgt)

SVReg (Ren et al. 2026, "The Content-Geometry Tradeoff in World Models"):
    R(Z) = E_u[ max(0, gamma - std(Z u))^2 ],  u uniform on the unit sphere.
Slowness (same paper, Eq. 2), variance-normalised so the slow block cannot shrink to cheat:
    R_slow = E||b_ctx - b_tgt||^2 / (2 tr Var(b)).

The pooled floor is what the linear / kNN probes see. One micro-batch has only 2*B pooled rows
(16 at batch size 8), too few to estimate spread in 128 dims, so pooled rows from earlier
micro-batches of the same gradient-accumulation window are kept in a detached queue. The
weights do not change inside a window, so the queue is not stale. Call reset_queue() after
every optimizer.step() and around validation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_5d(x):
    # Encoder / predictor may return (B, C, H, W); the rest of the repo uses (B, C, T, H, W).
    return x.unsqueeze(2) if x.dim() == 4 else x


def sliced_variance_floor(z, gamma, num_dirs, z_extra=None, eps=1e-4):
    """z: (N, D) rows with gradient; z_extra: optional (M, D) detached rows for the estimate."""
    z = z.float()
    rows = z if z_extra is None else torch.cat([z, z_extra], 0)
    u = torch.randn(z.shape[1], num_dirs, device=z.device)   # global RNG, seeded with 42 in train_jepa.py
    u = u / u.norm(dim=0, keepdim=True)
    std = torch.sqrt((rows @ u).var(dim=0, unbiased=False) + eps)
    return F.relu(gamma - std).pow(2).mean()


class PooledSlowSVRegLoss(nn.Module):
    uses_ctx = True  # tells JepaTrainer.pred_fn to pass the context embedding

    def __init__(self, sim_coeff=2.0, lam_tok=10.0, lam_glob=10.0, beta=1.0,
                 gamma_tok=1.0, gamma_glob=0.5, num_dirs=512, num_slow=16,
                 queue_rows=512, min_glob_rows=128):
        super().__init__()
        self.sim_coeff, self.lam_tok, self.lam_glob, self.beta = sim_coeff, lam_tok, lam_glob, beta
        self.gamma_tok, self.gamma_glob = gamma_tok, gamma_glob
        self.num_dirs, self.num_slow = num_dirs, num_slow
        self.queue_rows, self.min_glob_rows = queue_rows, min_glob_rows
        self.queue = []

    def reset_queue(self):
        self.queue = []

    def _queue_tensor(self):
        return torch.cat(self.queue, 0) if self.queue else None

    def _push(self, rows):
        self.queue.append(rows.detach().float())
        while sum(q.shape[0] for q in self.queue) > self.queue_rows and len(self.queue) > 1:
            self.queue.pop(0)

    def forward(self, pred, tgt, ctx):
        pred, tgt, ctx = _to_5d(pred), _to_5d(tgt), _to_5d(ctx)
        repr_loss = F.mse_loss(pred, tgt)

        # Token level: every (t, h, w) location of ctx and tgt is one row, like the baseline VICReg.
        C = tgt.shape[1]
        tok = torch.cat([tgt, ctx], 0).permute(0, 2, 3, 4, 1).reshape(-1, C)
        svreg_tok = sliced_variance_floor(tok, self.gamma_tok, self.num_dirs)

        # Global level: mean-pooled embeddings (what the probes see), plus the detached queue.
        pooled = torch.cat([tgt, ctx], 0).float().mean(dim=(2, 3, 4))      # (2B, C)
        extra = self._queue_tensor()
        n_rows = pooled.shape[0] + (0 if extra is None else extra.shape[0])
        if n_rows >= self.min_glob_rows:
            svreg_glob = sliced_variance_floor(pooled, self.gamma_glob, self.num_dirs, z_extra=extra)
        else:
            svreg_glob = pooled.new_zeros(())

        # Slowness on the last num_slow channels: ctx and tgt windows come from the same trajectory.
        B = tgt.shape[0]
        b_tgt, b_ctx = pooled[:B, -self.num_slow:], pooled[B:, -self.num_slow:]
        b_all = pooled[:, -self.num_slow:]
        if extra is not None:
            b_all = torch.cat([b_all, extra[:, -self.num_slow:]], 0)
        tr_var = b_all.var(dim=0, unbiased=False).sum()
        slow_loss = (b_ctx - b_tgt).pow(2).sum(dim=1).mean() / (2.0 * tr_var + 1e-6)

        self._push(pooled)

        loss = (self.sim_coeff * repr_loss + self.lam_tok * svreg_tok
                + self.lam_glob * svreg_glob + self.beta * slow_loss)
        return {
            'loss': loss,
            'repr_loss': repr_loss,
            'svreg_tok': svreg_tok,
            'svreg_glob': svreg_glob,
            'slow_loss': slow_loss,
            'glob_rows': torch.tensor(float(n_rows), device=loss.device),
        }
