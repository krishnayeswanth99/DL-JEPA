import copy
import torch
import torch.nn.functional as F
import torch.distributed as dist
from functools import partial
from einops import rearrange
from collections import defaultdict

from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, ConvDecoder

def get_model_and_loss_cnn(dims, num_res_blocks, num_frames, in_chans=2, sim_coeff=25, std_coeff=25, cov_coeff=1):
    encoder = ConvEncoder(
        dims=dims,
        in_chans=in_chans,
        num_res_blocks=num_res_blocks,
        num_frames=num_frames,
    )
    loss = partial(vicreg_loss_3d,
                sim_coeff=sim_coeff,
                std_coeff=std_coeff,
                cov_coeff=cov_coeff,
                n_chunks=5)
    predictor = ConvPredictor(dims=list(reversed(encoder.dims))[:2])
    
    return encoder, predictor, loss

def vicreg_loss_3d(
    x, y, sim_coeff, std_coeff, cov_coeff, n_chunks=10,
    num_groups=1,
    fp32_stats=False,
    zscore_for_cov=False,
    adaptive_cov_scale=False
):
    """
    x,y: (B, C, T, H, W)
    """

    # Flatten to (N, C) where N = B*T*H*W
    x = rearrange(x, 'b c t h w -> (b t h w) c')
    y = rearrange(y, 'b c t h w -> (b t h w) c')

    N = x.shape[0]

    # Shuffle rows to decorrelate neighborhoods, then chunk
    shuffle_idx = torch.randperm(N, device=x.device)
    x_shuffled = x[shuffle_idx]
    y_shuffled = y[shuffle_idx]

    # Ensure chunks are valid (keep chunks >=1 and not smaller than ~C_group*8)
    n_chunks = max(1, int(n_chunks))
    x_chunks = x_shuffled.chunk(n_chunks, dim=0)
    y_chunks = y_shuffled.chunk(n_chunks, dim=0)

    # Return mean over chunks
    losses = defaultdict(list)
    for x_chunk, y_chunk in zip(x_chunks, y_chunks):
        out = vicreg_loss(
            x_chunk, y_chunk, sim_coeff, std_coeff, cov_coeff,
            num_groups=num_groups, fp32_stats=fp32_stats,
            zscore_for_cov=zscore_for_cov, adaptive_cov_scale=adaptive_cov_scale
        )
        (loss, repr_loss, std_loss, cov_loss,
         std_loss_x, std_loss_y, cov_loss_x, cov_loss_y) = out

        losses['loss'].append(loss)
        losses['repr_loss'].append(repr_loss)
        losses['std_loss'].append(std_loss)
        losses['cov_loss'].append(cov_loss)
        losses['std_loss_x'].append(std_loss_x)
        losses['std_loss_y'].append(std_loss_y)
        losses['cov_loss_x'].append(cov_loss_x)
        losses['cov_loss_y'].append(cov_loss_y)

    return {k: torch.stack(v).mean() for k, v in losses.items()}


def vicreg_loss(
    x, y, sim_coeff, std_coeff, cov_coeff,
    num_groups=8, fp32_stats=True, zscore_for_cov=False, adaptive_cov_scale=False
):
    """
    x, y: (N, C)
    Group-wise covariance penalty for stability when N << C.
    """
    N, C = x.shape
    assert C % num_groups == 0, f"C={C} must be divisible by num_groups={num_groups}"
    Cg = C // num_groups

    def off_diagonal(m):
        n, m_ = m.shape
        assert n == m_
        return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    # ---- representation loss (keep in original dtype) ----
    repr_loss = F.mse_loss(x, y)

    # For stats, optionally upcast to fp32 for stability
    xs = x.float() if fp32_stats else x
    ys = y.float() if fp32_stats else y

    # Center
    xs = xs - xs.mean(dim=0)
    ys = ys - ys.mean(dim=0)

    # ---- variance (same as your impl) ----
    std_x = torch.sqrt(xs.var(dim=0, unbiased=False) + 1e-4)
    std_y = torch.sqrt(ys.var(dim=0, unbiased=False) + 1e-4)
    std_loss_x = torch.mean(F.relu(1.0 - std_x)) / 2.0
    std_loss_y = torch.mean(F.relu(1.0 - std_y)) / 2.0
    std_loss = std_loss_x + std_loss_y

    # ---- (optional) z-score before covariance so cov ~ correlations ----
    if zscore_for_cov:
        sx = std_x.detach().clamp_min(1e-3)
        sy = std_y.detach().clamp_min(1e-3)
        xs = xs / sx
        ys = ys / sy

    # ---- group-wise covariance ----
    cov_loss_x = xs.new_tensor(0.0)
    cov_loss_y = ys.new_tensor(0.0)

    # Optional: adapt cov weight when N is small relative to Cg
    # scale ~ 1 when N >= 8*Cg, smaller otherwise
    if adaptive_cov_scale:
        scale = min(1.0, float(N) / float(8 * Cg))
    else:
        scale = 1.0

    for g in range(num_groups):
        xg = xs[:, g*Cg:(g+1)*Cg]
        yg = ys[:, g*Cg:(g+1)*Cg]

        # covariance within group (unbiased=False to match above var)
        cov_xg = (xg.T @ xg) / max(1, (N - 1))
        cov_yg = (yg.T @ yg) / max(1, (N - 1))

        cov_loss_x = cov_loss_x + off_diagonal(cov_xg).pow_(2).sum().div(Cg)
        cov_loss_y = cov_loss_y + off_diagonal(cov_yg).pow_(2).sum().div(Cg)

    cov_loss_x = cov_loss_x / num_groups
    cov_loss_y = cov_loss_y / num_groups
    cov_loss = scale * (cov_loss_x + cov_loss_y)

    total_loss = (
        sim_coeff * repr_loss
        + std_coeff * std_loss
        + cov_coeff * cov_loss
    )

    return total_loss, repr_loss, std_loss, cov_loss, std_loss_x, std_loss_y, cov_loss_x, cov_loss_y

# randall's method: match distribution of embeddings to isotropic Gaussian
class BCS(torch.nn.Module):
    def __init__(self, num_slices=1024):
        super().__init__()
        self.num_slices = num_slices
        self.step = 0

    @staticmethod
    def epps_pulley(x):
        def all_reduce(x, op):
            if dist.is_available() and dist.is_initialized():
                op = dist.nn.ReduceOp.__dict__[op]
                dist.nn.all_reduce(x, op=op)
                return x
            else:
                return x

        # integration points
        t = torch.linspace(-4, 4, 17, device=x.device)
        # theoretical CF for N(0, 1)
        exp_f = torch.exp(-0.5 * t**2)
        # ECF
        x_t = x.unsqueeze(2) * t  # (N, M, T)
        ecf = (1j * x_t).exp().mean(0)
        ecf = all_reduce(ecf, op="AVG")
        # weighted L2 distance
        err = exp_f * (ecf - exp_f).abs() ** 2
        T = torch.trapz(err, t, dim=1)
        return T

    def forward(self, x, y):
        views = torch.cat([x.unsqueeze(0), y.unsqueeze(0)], dim=0)
        with torch.no_grad():
            dev = views.device
            g = torch.Generator(device=dev)
            g.manual_seed(self.step)
            proj_shape = (views.size(2), self.num_slices)
            A = torch.randn(proj_shape, device=dev, generator=g)
            A /= A.norm(p=2, dim=0)
        views_A = views @ A
        self.step += 1
        return sum(self.epps_pulley(v).mean() for v in views_A) / len(views)

_BCS_CACHE = {}
_POOL_QUEUE = [None]   # recent pooled embeddings (detached), so the covariance sees more than 8 samples

def vicreg_loss_bcs(x, y, sim_coeff, bcs_coeff, num_slices=1024, pool_std_coeff=0.0, pool_std_target=0.3,
                    pool_cov_coeff=0.0, pool_queue_size=256, pool_cov_rescale=False, pool_bcs_coeff=0.0):
    # Reuse one BCS object so its step counter advances and every call draws new random directions
    # (a fresh BCS per call always had step=0, i.e. the same 1024 directions forever).
    if num_slices not in _BCS_CACHE:
        _BCS_CACHE[num_slices] = BCS(num_slices=num_slices)
    bcs = _BCS_CACHE[num_slices]

    # Pooled-variance term: SIGReg only sees tokens, so nothing keeps the per-sample (spatially averaged)
    # embeddings apart. Hinge each channel's std across the batch up to pool_std_target.
    pooled = y.mean(dim=(2, 3, 4))                                   # (B, C), what the probe sees
    pool_std_loss = F.relu(pool_std_target - pooled.std(dim=0)).mean()

    # Pooled-covariance term: the std hinge alone is met by all channels moving along one axis (rank 1).
    # Penalise the mean squared off-diagonal correlation of [current batch; queue]: 1 at rank 1, ~1/N if decorrelated.
    q = _POOL_QUEUE[0]
    z = pooled if q is None else torch.cat([pooled, q])
    z = (z - z.mean(0)) / (z.std(0) + 1e-4)
    corr = z.T @ z / (z.shape[0] - 1)
    C = corr.shape[0]
    pool_cov_loss = (corr.pow(2).sum() - corr.diagonal().pow(2).sum()) / (C * (C - 1))
    if pool_cov_rescale:
        # Only the live rows carry gradient; scale it by rows/live rows (value unchanged), as if every row were live.
        k = z.shape[0] / pooled.shape[0]
        pool_cov_loss = pool_cov_loss + (k - 1.0) * (pool_cov_loss - pool_cov_loss.detach())
    # Pooled SIGReg: the same Epps-Pulley test, on the z-scored [batch; queue] rows. Scale is left to the std
    # hinge (token SIGReg already fixes the total); this tests shape and isotropy at the clip level.
    # Only computed when on, so default runs draw the same token directions as before.
    pool_bcs_loss = bcs(z, z) if pool_bcs_coeff > 0 else z.new_zeros(())
    if pooled.requires_grad:   # training only, so val batches don't enter the queue
        _POOL_QUEUE[0] = pooled.detach() if q is None else torch.cat([pooled.detach(), q])[:pool_queue_size]

    # Flatten to (N, C) where N = B*T*H*W: every spatial location is a sample, as in vicreg_loss_3d.
    # (Flattening each sample to one vector left only B=8 points per step for the Gaussian test.)
    x = rearrange(x, 'b c t h w -> (b t h w) c')
    y = rearrange(y, 'b c t h w -> (b t h w) c')

    sim_loss = F.mse_loss(x, y)
    bcs_loss = bcs(x, y)

    loss_dict = {
        'loss': sim_coeff * sim_loss + bcs_coeff * bcs_loss + pool_std_coeff * pool_std_loss + pool_cov_coeff * pool_cov_loss
                + pool_bcs_coeff * pool_bcs_loss,
        'sim_loss': sim_loss,
        'bcs_loss': bcs_loss,
        'pool_std_loss': pool_std_loss,
        'pool_cov_loss': pool_cov_loss,
        'pool_bcs_loss': pool_bcs_loss,
    }
    return loss_dict

def active_matter_d4(x, g):
    """Apply one of the 8 square symmetries (g = 0..7; 0 is identity) to active_matter inputs (B, 11, T, H, W).
    Channels: c | u_x u_y | D_xx D_xy D_yx D_yy | E_xx E_xy E_yx E_yy, x along H. The box is periodic and
    isotropic, so these map a valid state to a valid state with the same alpha and zeta; vector and tensor
    components must be transformed along with the grid."""
    transpose, flip_h, flip_w = g & 1, g & 2, g & 4
    if transpose:   # swap x and y
        x = x.transpose(-1, -2)[:, [0, 2, 1, 6, 5, 4, 3, 10, 9, 8, 7]]
    sign = torch.ones(11, device=x.device, dtype=x.dtype)
    if flip_h:      # x -> -x
        x = x.flip(-2); sign[[1, 4, 5, 8, 9]] *= -1
    if flip_w:      # y -> -y
        x = x.flip(-1); sign[[2, 4, 5, 8, 9]] *= -1
    return x * sign.view(1, 11, *([1] * (x.dim() - 2)))

def get_decoder(dims):
    return ConvDecoder(dims=dims)

def get_autoencoder(dims, in_chans=2):
    encoder = ConvEncoder(dims=dims, in_chans=in_chans)
    decoder = ConvDecoder(dims=list(reversed(dims)), out_chans=in_chans)
    return encoder, decoder

def active_matter_d4(x, g):
    """Apply one of the 8 square symmetries (g = 0..7; 0 is identity) to active_matter inputs (B, 11, T, H, W).
    Channels: c | u_x u_y | D_xx D_xy D_yx D_yy | E_xx E_xy E_yx E_yy, x along H. The box is periodic and
    isotropic, so these map a valid state to a valid state with the same alpha and zeta; vector and tensor
    components must be transformed along with the grid."""
    transpose, flip_h, flip_w = g & 1, g & 2, g & 4
    if transpose:   # swap x and y
        x = x.transpose(-1, -2)[:, [0, 2, 1, 6, 5, 4, 3, 10, 9, 8, 7]]
    sign = torch.ones(11, device=x.device, dtype=x.dtype)
    if flip_h:      # x -> -x
        x = x.flip(-2); sign[[1, 4, 5, 8, 9]] *= -1
    if flip_w:      # y -> -y
        x = x.flip(-1); sign[[2, 4, 5, 8, 9]] *= -1
    return x * sign.view(1, 11, *([1] * (x.dim() - 2)))
