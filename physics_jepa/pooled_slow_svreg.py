"""Pooled Slow SVReg anti-collapse loss for the physics JEPA (v3: v2 + relative band).

    L = sim_coeff * MSE(pred, tgt)
      + lam_tok  * SVReg(sample-centred token rows of ctx and tgt, floor gamma_tok)
      + lam_glob * SVReg(mean-pooled ctx and tgt + queue, floor gamma_glob)
      + beta     * slowness(last `num_slow` channels of pooled ctx vs pooled tgt)
      + lam_band_glob * Band(pooled ctx and tgt + queue, all channels)            [v3]
      + lam_band_slow * Band(pooled ctx and tgt + queue, last `num_slow` channels) [v3]
      + lam_barlow * BarlowTwins(pooled slow channels of distant pairs)          [Ishan v2]
      + lam_spectral * variance floor on selected pooled covariance ranks        [Ishan v2]

SVReg (Ren et al. 2026, "The Content-Geometry Tradeoff in World Models"):
    R(Z) = E_u[ max(0, gamma - std(Z u))^2 ],  u uniform on the unit sphere.
Slowness (same paper, Eq. 2), variance-normalised so the slow block cannot shrink to cheat:
    R_slow = E||b_ctx - b_tgt||^2 / (2 tr Var(b)).

Changes from v1, after the first cluster run collapsed (pooled spread -> 0, repr_loss -> 0):
  1. Token floor on SAMPLE-CENTRED tokens. v1 measured token spread over all positions, so an
     input-independent spatial pattern met the floor while every clip had the same pooled vector.
     v2 subtracts, at every (t, h, w), the mean over the samples of the micro-batch, so only
     variation BETWEEN clips counts. A fixed spatial pattern now scores zero spread.
  2. Pooled floor gradient at full strength. v1 estimated the pooled spread on 16 live rows plus
     ~500 detached queue rows, and the trainer divides every micro-batch loss by grad_accum_steps,
     so the pooled floor reached the encoder about 32x weaker than its weight suggests. v2 scales
     the gradient of the live rows by (all rows / live rows); the logged value is unchanged.
  3. Pooled floor starts after 32 rows (2 micro-batches) instead of 128. A 1-D variance along a
     random direction is well estimated from 32 rows.
  4. Slowness normalised by the variance of the LIVE rows only. In v1 the denominator came mostly
     from detached queue rows, so it gave almost no gradient and the term acted like an
     unnormalised pull toward constant features.
  5. Default beta lowered from 1.0 to 0.5.
  6. Extra logged diagnostics: pooled_std and tok_between_std (mean per-channel spread across
     samples). Both falling toward 0 is the early sign of collapse.

Change in v3, after the v2 run reached RankMe 4.8 (99% of pooled variance in 4 directions):
  7. Relative band. The v2 floors are absolute hinges: once one huge direction exists, every
     random direction picks up a share of it and clears the floor, so the floors stop acting and
     the big directions keep growing at no cost. The band measures each random direction against
     the AVERAGE direction, r_u = std(P u) / sqrt(tr Cov(P) / D), and penalises r_u < band_low
     (too weak) or r_u > band_high (too dominant). It is scale-free, so inflating features does
     not help. Applied once to all pooled channels and once to the slow block, which gives the
     slowness term the decorrelation rule of slow feature analysis (several independent slow
     features instead of one). With lam_band_glob = lam_band_slow = 0 the loss is exactly v2,
     including the random-number stream.

The queue keeps pooled rows from earlier micro-batches of the same accumulation window (the
weights do not change inside a window). Call reset_queue() after every optimizer.step() and
around validation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_5d(x):
    # Encoder / predictor may return (B, C, H, W); the rest of the repo uses (B, C, T, H, W).
    return x.unsqueeze(2) if x.dim() == 4 else x


def _directions(dim, num_dirs, device):
    u = torch.randn(dim, num_dirs, device=device)   # global RNG, seeded with 42 in train_jepa.py
    return u / u.norm(dim=0, keepdim=True)


def sliced_floor(rows, gamma, u, eps=1e-4):
    """rows: (N, D), already centred or not (variance is taken over rows)."""
    std = torch.sqrt((rows @ u).var(dim=0, unbiased=False) + eps)
    return F.relu(gamma - std).pow(2).mean()


def relative_band(rows, u, low, high, eps=1e-6):
    """Scale-free sliced band. rows: (N, D); u: (D, K) unit directions.
    r_u = std along u / average std per direction; penalise r_u outside [low, high]."""
    var_u = (rows @ u).var(dim=0, unbiased=False)
    avg = rows.var(dim=0, unbiased=False).sum() / rows.shape[1]
    r = torch.sqrt((var_u + eps) / (avg + eps))
    return (F.relu(low - r).pow(2) + F.relu(r - high).pow(2)).mean()


def barlow_twins(pairs, offdiag_weight, eps=1e-4):
    """Cross-correlation of paired slow features, shaped (pairs, two views, channels)."""
    with torch.autocast(device_type=pairs.device.type, enabled=False):
        pairs = pairs.float()
        centered = pairs - pairs.mean(dim=0)
        normalized = centered * (centered.square().mean(dim=0) + eps).rsqrt()
        context, distant = normalized.unbind(dim=1)
        correlation = context.T @ distant / pairs.shape[0]
        diagonal = correlation.diagonal()
        offdiagonal = correlation - torch.diag(diagonal)
        invariance = (diagonal - 1).square().mean()
        redundancy = offdiagonal.square().sum() / max(diagonal.numel() * (diagonal.numel() - 1), 1)
    return invariance + offdiag_weight * redundancy


def spectral_variance_floor(rows, first_rank, last_rank, fraction, eps=1e-6):
    """Raise selected covariance eigenvalues relative to the leading directions."""
    with torch.autocast(device_type=rows.device.type, enabled=False):
        rows = rows.float()
        centered = rows - rows.mean(dim=0)
        covariance = centered.T @ centered / rows.shape[0]
        variances = torch.linalg.eigvalsh(covariance).flip(dims=(0,)).clamp_min(0)
        # Keep gradients on the weaker directions so lowering stronger ones cannot pay the penalty.
        reference = variances[:last_rank].mean().detach().clamp_min(eps)
        selected = variances[first_rank - 1:last_rank] / reference
        return F.relu(fraction - selected).square().mean()


def _with_grad_scale(g, k):
    """Value g, gradient k * dg (live rows stand in for the detached queue rows)."""
    return g + (k - 1.0) * (g - g.detach())


@torch.no_grad()
def _spectrum_stats(rows):
    """RankMe (exp entropy of singular values) and top-eigenvalue share of centred rows."""
    x = rows - rows.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x.float())
    p = s / (s.sum() + 1e-12)
    rankme = torch.exp(-(p * torch.log(p + 1e-12)).sum())
    ev = s.pow(2)
    return rankme, ev[0] / (ev.sum() + 1e-12)


class PooledSlowSVRegLoss(nn.Module):
    uses_ctx = True  # tells JepaTrainer.pred_fn to pass the context embedding

    def __init__(self, sim_coeff=2.0, lam_tok=10.0, lam_glob=10.0, beta=0.5,
                 gamma_tok=1.0, gamma_glob=0.5, num_dirs=512, num_slow=16,
                 queue_rows=512, min_glob_rows=32,
                 lam_band_glob=0.0, lam_band_slow=0.0, band_low=0.5, band_high=2.0,
                 lam_barlow=0.0, barlow_offdiag_weight=0.2, min_barlow_pairs=64,
                 lam_spectral=0.0, spectral_first_rank=8, spectral_last_rank=32,
                 spectral_floor_fraction=0.1):
        super().__init__()
        self.sim_coeff, self.lam_tok, self.lam_glob, self.beta = sim_coeff, lam_tok, lam_glob, beta
        self.gamma_tok, self.gamma_glob = gamma_tok, gamma_glob
        self.num_dirs, self.num_slow = num_dirs, num_slow
        self.queue_rows, self.min_glob_rows = queue_rows, min_glob_rows
        self.lam_band_glob, self.lam_band_slow = lam_band_glob, lam_band_slow
        self.band_low, self.band_high = band_low, band_high
        self.lam_barlow = lam_barlow
        self.barlow_offdiag_weight = barlow_offdiag_weight
        self.min_barlow_pairs = min_barlow_pairs
        self.lam_spectral = lam_spectral
        self.spectral_first_rank = spectral_first_rank
        self.spectral_last_rank = spectral_last_rank
        self.spectral_floor_fraction = spectral_floor_fraction
        if not (lam_barlow >= 0 and lam_spectral >= 0):
            raise ValueError("Barlow Twins and spectral floor weights must be nonnegative.")
        if lam_barlow and (not 2 <= min_barlow_pairs <= queue_rows // 2 or barlow_offdiag_weight < 0):
            raise ValueError("Barlow Twins needs at least two pairs, a queue with room for them, and a nonnegative off-diagonal weight.")
        if lam_spectral and (not 1 <= spectral_first_rank <= spectral_last_rank or not 0 < spectral_floor_fraction <= 1):
            raise ValueError("The spectral floor needs an ordered positive rank range and a fraction in (0, 1].")
        self.reset_queue()

    def reset_queue(self):
        self.queue = []
        self.pair_queue = None

    def _push(self, rows):
        self.queue.append(rows.detach())
        while sum(q.shape[0] for q in self.queue) > self.queue_rows and len(self.queue) > 1:
            self.queue.pop(0)

    def _distant_pair_loss(self, context_slow, distant, zero):
        if distant is None:
            raise ValueError("Barlow Twins needs a distant training window for each context.")
        distant_slow = _to_5d(distant)[:, -self.num_slow:].float().mean(dim=(2, 3, 4))
        live = torch.stack((context_slow, distant_slow), dim=1)
        pairs = live if self.pair_queue is None else torch.cat([self.pair_queue, live], dim=0)
        self.pair_queue = pairs[-(self.queue_rows // 2):].detach()
        if pairs.shape[0] < self.min_barlow_pairs:
            return zero
        return _with_grad_scale(barlow_twins(pairs, self.barlow_offdiag_weight), pairs.shape[0] / live.shape[0])

    def forward(self, pred, tgt, ctx, distant=None):
        pred, tgt, ctx = _to_5d(pred), _to_5d(tgt), _to_5d(ctx)
        repr_loss = F.mse_loss(pred, tgt)

        enc = torch.cat([tgt, ctx], 0).float()            # (2B, C, T, H, W)
        C = enc.shape[1]
        u = _directions(C, self.num_dirs, enc.device)

        # 1. Token floor on sample-centred tokens: spread BETWEEN clips at each location.
        centred = enc - enc.mean(dim=0, keepdim=True)
        tok = centred.permute(0, 2, 3, 4, 1).reshape(-1, C)
        svreg_tok = sliced_floor(tok, self.gamma_tok, u)

        # 2./3. Pooled floor (what the probes see), live rows + detached queue, gradient rescaled.
        pooled = enc.mean(dim=(2, 3, 4))                   # (2B, C)
        n_live = pooled.shape[0]
        extra = torch.cat(self.queue, 0) if self.queue else None
        n_rows = n_live + (0 if extra is None else extra.shape[0])
        zero = pooled.new_zeros(())
        band_glob, band_slow, rankme_q, top_share_q = zero, zero, zero, zero
        spectral_loss = zero
        use_spectral = self.training and self.lam_spectral > 0
        if use_spectral and self.spectral_last_rank > C:
            raise ValueError("The spectral floor rank range exceeds the encoder width.")
        if n_rows >= self.min_glob_rows:
            rows = pooled if extra is None else torch.cat([pooled, extra], 0)
            k = n_rows / n_live
            svreg_glob = _with_grad_scale(sliced_floor(rows, self.gamma_glob, u), k)
            # 7. Relative band (v3) on all channels and on the slow block.
            if self.lam_band_glob > 0:
                band_glob = _with_grad_scale(
                    relative_band(rows, u, self.band_low, self.band_high), k)
            if self.lam_band_slow > 0:
                u_s = _directions(self.num_slow, self.num_dirs, enc.device)
                band_slow = _with_grad_scale(
                    relative_band(rows[:, -self.num_slow:], u_s, self.band_low, self.band_high), k)
            if use_spectral and n_rows >= 2 * self.spectral_last_rank:
                spectral_loss = _with_grad_scale(spectral_variance_floor(
                    rows, self.spectral_first_rank, self.spectral_last_rank, self.spectral_floor_fraction), k)
            rankme_q, top_share_q = _spectrum_stats(rows.detach())
        else:
            svreg_glob = zero

        # 4. Slowness on the last num_slow channels, normalised by the live rows' variance.
        B = tgt.shape[0]
        b = pooled[:, -self.num_slow:]
        b_tgt, b_ctx = b[:B], b[B:]
        tr_var = b.var(dim=0, unbiased=False).sum()
        slow_loss = (b_ctx - b_tgt).pow(2).sum(dim=1).mean() / (2.0 * tr_var + 1e-6)

        self._push(pooled)

        loss = (self.sim_coeff * repr_loss + self.lam_tok * svreg_tok
                + self.lam_glob * svreg_glob + self.beta * slow_loss
                + self.lam_band_glob * band_glob + self.lam_band_slow * band_slow)
        extra_metrics = {}
        if self.training and self.lam_barlow > 0:
            barlow_loss = self._distant_pair_loss(b_ctx, distant, zero)
            loss = loss + self.lam_barlow * barlow_loss
            extra_metrics["barlow_loss"] = barlow_loss.detach()
        if use_spectral:
            loss = loss + self.lam_spectral * spectral_loss
            extra_metrics["spectral_floor"] = spectral_loss.detach()
        with torch.no_grad():
            pooled_std = pooled.std(dim=0).mean()
            tok_between_std = tok.std(dim=0).mean()
        return {
            'loss': loss,
            'repr_loss': repr_loss,
            'svreg_tok': svreg_tok,
            'svreg_glob': svreg_glob.detach() + 0.0 * svreg_glob,  # logged value = g
            'slow_loss': slow_loss,
            'glob_rows': torch.tensor(float(n_rows), device=loss.device),
            'pooled_std': pooled_std,
            'tok_between_std': tok_between_std,
            'band_glob': band_glob.detach() + 0.0 * band_glob,   # logged value; gradient via 'loss'
            'band_slow': band_slow.detach() + 0.0 * band_slow,
            'rankme_queue': rankme_q,          # RankMe of live + queued pooled rows (128 max)
            'top_eig_share': top_share_q,      # share of pooled variance in the top direction
            **extra_metrics,
        }
