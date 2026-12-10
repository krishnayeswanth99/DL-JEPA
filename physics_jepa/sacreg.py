"""SACReg-style spectral anti-collapse loss for the physics JEPA.

    L = sim_coeff * MSE(pred, tgt)
      + lam_spec * SACReg(pooled rows)
      + cov_coeff * CovOff(pooled rows)   (0.0 = off, the entry config)
      + beta_eff * slowness(last `num_slow` pooled channels)

SACReg term: lambda-JEPA, "Spectral Anti-Collapse Regularization",
arXiv 2609.35288 (Demirel et al., Sep 2026), applied to the mean-pooled
window embeddings:

    SACReg(R) = 1/2 [ ||mean(R)||^2 + tr(Cov(R)) - logdet(Cov(R) + eps I) - d ]

The -logdet is a barrier: it explodes as any covariance eigenvalue heads
to zero, so no single latent direction may die, no matter how large the
rest of the spectrum grows. The mean term closes the drift escape hatch;
the trace term caps the total scale. The unique minimizer is a
zero-mean, isotropic covariance.

CovOff term: the off-diagonal covariance penalty of VICReg
(arXiv 2105.04906) / Barlow Twins (arXiv 2103.03230),

    CovOff(R) = (1/d) sum_{i != j} Cov(R)_ij^2

The logdet barrier only pushes hard near zero eigenvalues; CovOff
penalizes correlation and mid-range concentration everywhere in the
spectrum, where linear-probe content can hide while the barrier reads
healthy (Ren et al., arXiv 2611.35007: a missing covariance term is a
structural cause of spectrum concentration). It is carried as a cited
ablation, off by default.

Slowness term: the public form of Ren et al., arXiv 2611.35007 (Eq. 2),
a variance-normalized slow-feature objective on a small fixed block of
channels. Normalization by tr Var means the block cannot shrink its way
out of the penalty; it protects factors that stay constant along a
trajectory, which is exactly what our per-trajectory labels are.
beta = 0 switches the whole term off (the pure-SACReg entry).
beta_warmup_epoch > 0 delays the term until the given epoch; measured
at 30 epochs, delaying it to epoch 6 reproduces the beta = 0 result,
so the term's benefit accrues during the first epochs of formation
(see docs/sacreg-screen-progress.md, round 2).

Row supply: the barrier needs >= d rows for a full-rank covariance, but
one micro-batch gives only 2B pooled rows (16 at batch 8). Rows are
therefore collected across the gradient-accumulation window, inside
which the weights do not change. The window value uses all rows; the
gradient flows only through this rank's live rows and is rescaled by
(all_rows / live_rows) so the micro-batch gradient carries the
magnitude of the full-window computation. The same device is used by
the VICReg-family queue implementations in the literature.

Distributed: under DDP each rank sees only its half of the batch, so
before extending the window we all-gather the pooled rows of the step
(keeping only this rank's own rows live, the rest detached).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_5d(x):
    # Encoder / predictor may return (B, C, H, W); the rest of the repo uses (B, C, T, H, W).
    return x.unsqueeze(2) if x.dim() == 4 else x


class SACRegLoss(nn.Module):
    # Tells JepaTrainer.pred_fn to pass the context embedding as a third
    # argument (the slowness term needs both windows of the pair).
    uses_ctx = True

    def __init__(self, sim_coeff=2.0, lam_spec=10.0, beta=0.0,
                 num_slow=16, eps=1e-4, cov_coeff=0.0, beta_warmup_epoch=0):
        super().__init__()
        self.sim_coeff, self.lam_spec, self.beta = sim_coeff, lam_spec, beta
        self.num_slow, self.eps = num_slow, eps
        # Off-diagonal covariance penalty weight; 0 keeps the loss
        # identical to the entry configuration.
        self.cov_coeff = cov_coeff
        # Epoch before which the slowness term stays off.
        self.beta_warmup_epoch = beta_warmup_epoch
        # Barrier activation threshold, fixed at first forward to d + 1.
        self.min_rows = None
        # Detached history of the current accumulation window.
        self.rows = None
        # Set by the trainer at the top of each epoch loop.
        self.current_epoch = 0

    def reset_rows(self):
        # Called by the trainer at validation start (val batches are
        # unshuffled single-trajectory windows) and after every
        # optimizer.step() (weights change; the window restarts).
        self.rows = None

    def on_optimizer_step(self):
        self.reset_rows()

    def _all_gather(self, pooled):
        # Single-process: nothing to do. DDP: make every rank's rows visible
        # to the covariance; keep only our own rows gradient-carrying.
        if not (torch.distributed.is_available()
                and torch.distributed.is_initialized()):
            return pooled
        world = torch.distributed.get_world_size()
        if world == 1:
            return pooled
        local = pooled
        others = [torch.zeros_like(local) for _ in range(world)]
        torch.distributed.all_gather(others, local)
        rank = torch.distributed.get_rank()
        return torch.cat([pooled if r == rank else others[r]
                          for r in range(world)], 0)

    def forward(self, pred, tgt, ctx):
        pred, tgt, ctx = _to_5d(pred), _to_5d(tgt), _to_5d(ctx)
        repr_loss = F.mse_loss(pred, tgt)

        # Mean-pooled 128-d row per window, shape (2B, C); ctx and tgt rows
        # sit in the first and second halves of the cat order.
        local = torch.cat([tgt, ctx], 0).float().mean(dim=(2, 3, 4))
        B = tgt.shape[0]

        # --- slowness on the last channels (pairs live inside one micro-batch) ---
        # Warmup gate: measured at 30 epochs, the term's benefit accrues in
        # the first epochs; the gate exists to test that, not as a default.
        beta_eff = self.beta if self.current_epoch >= self.beta_warmup_epoch else 0.0
        if beta_eff > 0:
            b = local[:, -self.num_slow:]
            b_tgt, b_ctx = b[:B], b[B:]
            num = (b_ctx - b_tgt).pow(2).sum(dim=1).mean()
            tr_var = b.var(dim=0, unbiased=False).sum()
            slow_loss = num / (2.0 * tr_var + self.eps)
        else:
            slow_loss = local.new_zeros(())

        # --- SACReg barrier (and optional CovOff) on the window rows ---
        pooled = self._all_gather(local)
        # live = THIS rank's grad-carrying rows only. DDP's mean-allreduce
        # then averages the per-rank k-scaled gradients, and full-window
        # magnitude survives; counting the gathered rows instead would
        # shrink the effective lam_spec by 1/world_size.
        live = local.shape[0]
        d = local.shape[1]
        if self.min_rows is None:
            # A centered covariance needs one more row than the dimension
            # to be full-rank with confidence.
            self.min_rows = d + 1

        window = pooled if self.rows is None else torch.cat([self.rows, pooled], 0)
        # Detached history for the micro-batches still to come in this window.
        self.rows = window.detach()
        n = window.shape[0]

        if n >= self.min_rows:
            mu = window.mean(dim=0)
            xc = window - mu
            cov = (xc.t() @ xc) / n
            cov_pd = cov + self.eps * torch.eye(d, device=cov.device, dtype=cov.dtype)
            logdet = torch.linalg.slogdet(cov_pd)[1]
            sacreg = 0.5 * (mu.pow(2).sum() + cov.trace() - logdet - d)
            # Value = exact window statistic; gradient only through this
            # step's live rows, rescaled to full-window magnitude.
            k = n / live
            sacreg = sacreg + (k - 1.0) * (sacreg - sacreg.detach())
            if self.cov_coeff > 0:
                # (1/d) * sum of squared off-diagonal covariance entries,
                # same window rows, same live-row rescale as the barrier.
                off_mask = 1.0 - torch.eye(d, device=cov_pd.device, dtype=cov_pd.dtype)
                cov_loss = (cov_pd.pow(2) * off_mask).sum() / d
                cov_loss = cov_loss + (k - 1.0) * (cov_loss - cov_loss.detach())
            else:
                cov_loss = pooled.new_zeros(())
        else:
            logdet = pooled.new_zeros(())
            sacreg = pooled.new_zeros(())
            cov_loss = pooled.new_zeros(())
        n_rows = torch.tensor(float(n), device=local.device)

        # --- total ---
        loss = (self.sim_coeff * repr_loss
                + self.lam_spec * sacreg
                + self.cov_coeff * cov_loss
                + beta_eff * slow_loss)

        with torch.no_grad():
            # Early-collapse tell: per-channel spread across the batch.
            pooled_std = local.std(dim=0).mean()

        return {
            'loss': loss,
            'repr_loss': repr_loss,
            'sacreg': sacreg,
            'cov_loss': cov_loss,
            'logdet': logdet,
            'slow_loss': slow_loss,
            'pooled_std': pooled_std,
            'n_rows': n_rows,
        }
