"""Smoke test for the sigreg-v6-encoder port. Run inside the sigv6 worktree:

    cd /home/bars/DL-JEPA-sigv6
    THE_WELL_DATA_DIR=/home/bars/DL-JEPA/data/datasets \
    CUDA_VISIBLE_DEVICES=1 /home/bars/venv/bin/python smoke_sigv6.py

Checks, in order:
  1. configs/train_activematter_sigreg_v6.yaml composes to the SIGReg
     baseline's loss (sim 2, bcs 1, all pooled/flip terms off, seed 42)
     plus the three v6 encoder flags, inheriting everything else from the
     provided base config.
  2. get_model_and_loss_cnn builds the v6 encoder from the config.
  3. The training dataloader (noise_std=1.0) yields 12-channel windows.
  4. The nematic channel is computed before noise: on the same window index,
     the noisy dataset's 12th channel equals the clean dataset's, stays
     identical across noise draws (while channels 1-11 change), equals the
     direct call, and the ConvEncoder's in-forward fallback on 11 inputs
     produces the same encoder output as feeding the supplied 12 channels.
  5. active_matter_d4 on 12 channels equals (d4 on 11 channels) with the
     nematic channel of the transformed state appended, for all 8
     symmetries; the nematic channel itself only moves with the grid.
  6. A full training step like train_jepa.pred_fn (the baseline SIGReg loss;
     the flip pass runs only when flip_inv_coeff > 0, which is 0 here, so
     check 5 is what exercises the ported d4 transform) runs forward and
     backward; encoder parameters receive gradients. Coefficients are read
     from the config.
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from physics_jepa.utils.hydra import compose
from physics_jepa.model import get_model_and_loss_cnn, active_matter_d4, vicreg_loss_bcs
from physics_jepa.utils.tensors import active_matter_nematic_order
from physics_jepa import data as pjd

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # CPU when the GPUs are all serving

# 1. config composes to the intended training payload
cfg = compose("configs/train_activematter_sigreg_v6.yaml")
assert cfg.train.sim_coeff == 2 and cfg.train.bcs_coeff == 1, "provided SIGReg baseline loss"
assert cfg.train.pool_std_coeff == 0.0 and cfg.train.pool_cov_coeff == 0.0, "pooled terms off in the baseline"
assert cfg.train.pool_bcs_coeff == 0.0 and cfg.train.flip_inv_coeff == 0.0, "flip and pooled SIGReg off"
assert cfg.train.noise_std == 1.0 and cfg.train.num_epochs == 30 and cfg.train.batch_size == 8, "protocol"
assert cfg.dataset.num_frames == 4, "frames"
assert cfg.get("seed", 42) == 42, "seed lives at the top level, not under train"
enc_cfg = cfg.model.encoder
assert enc_cfg.nematic_order and enc_cfg.multiscale_fusion and enc_cfg.late_temporal_fusion, "encoder flags"
print("1. config OK: sim 2, bcs 1, pooled and flip terms off, 30 epochs, batch 8, all three flags on")

# 2. the encoder builds with the flags and the v6 geometry
encoder, predictor, _ = get_model_and_loss_cnn(
    list(cfg.model.dims), list(cfg.model.num_res_blocks), cfg.dataset.num_frames,
    in_chans=cfg.dataset.num_chans, encoder_options=cfg.model.get("encoder"))
encoder = encoder.to(DEVICE)
stem_w = encoder.downsample_layers[0][0].weight
assert stem_w.shape[1] == 12, f"stem must take 12 channels, got {stem_w.shape[1]}"
assert encoder.temporal_fusion is not None and encoder.multiscale_fusion is not None, "v6 modules"
print("2. encoder OK: stem in=12, temporal_fusion and multiscale_fusion present,",
      sum(p.numel() for p in encoder.parameters()), "params")

# 3. the training dataloader emits 12-channel windows
train_loader = pjd.get_train_dataloader_from_cfg(cfg, stage="train", world_size=1)
batch = next(iter(train_loader))
ctx = batch["context"]
assert ctx.shape[1] == 12, f"training context must have 12 channels, got {tuple(ctx.shape)}"
print("3. data OK: training batch context", tuple(ctx.shape), "with noise_std", cfg.train.noise_std)

# 4. the nematic channel is computed before noise; the fallback agrees
data_root = os.environ["THE_WELL_DATA_DIR"]
ds_kwargs = dict(data_dir=os.path.join(data_root, "active_matter"),
                 num_frames=int(cfg.dataset.num_frames), split="train",
                 resolution=(int(cfg.dataset.resolution), int(cfg.dataset.resolution)))
clean_ds = pjd.WellDatasetForJEPA(noise_std=0.0, nematic_order=True, **ds_kwargs)
noisy_ds = pjd.WellDatasetForJEPA(noise_std=1.0, nematic_order=True, **ds_kwargs)
c0 = clean_ds[0]["context"]
n_a = noisy_ds[0]["context"]   # first draw of the noise
n_b = noisy_ds[0]["context"]   # second draw: fresh noise, same window
assert c0.shape[0] == 12 and n_a.shape[0] == 12
# the noisy dataset's channel 12 equals the clean dataset's: noise never touches it
assert torch.equal(c0[11:12], n_a[11:12]), "nematic channel must be computed before noise"
assert torch.equal(n_a[11:12], n_b[11:12]), "nematic channel identical across noise draws"
assert not torch.allclose(n_a[:11], n_b[:11]), "channels 1-11 must differ between noise draws"
# and it is the direct computation on the clean window
assert torch.equal(c0[11:12], active_matter_nematic_order(c0[:11])), "channel 12 vs direct call"
# ConvEncoder fallback (the eval path feeds 11 channels): same output as the
# supplied 12-channel input, since forward computes the same channel in-place
with torch.no_grad():
    z_fallback = encoder(c0[:11].unsqueeze(0).to(DEVICE))
    z_supplied = encoder(c0.unsqueeze(0).to(DEVICE))
assert torch.allclose(z_fallback, z_supplied, atol=1e-4), "ConvEncoder fallback vs supplied channel"
print("4. nematic OK: pre-noise (proven on noisy vs clean windows), stable across draws,",
      "direct call and ConvEncoder fallback all agree; values",
      float(c0[11:12].mean()), "mean,", float(c0[11:12].std()), "std")

# 5. d4 on 12 channels == d4 on 11 + nematic of the transformed state
for g in range(8):
    out12 = active_matter_d4(c0.unsqueeze(0), g)
    out11 = active_matter_d4(c0[:11].unsqueeze(0), g)
    expect12 = torch.cat((out11, active_matter_nematic_order(out11)), dim=1)
    assert torch.allclose(out12, expect12, atol=1e-5), f"12-channel d4 mismatch at g={g}"
print("5. d4 OK: all 8 square symmetries carry the nematic channel correctly")

# 6. one pred_fn replica: the baseline SIGReg loss, coefficients from the config
# (the flip pass only runs when flip_inv_coeff > 0, which is 0 in this baseline)
encoder.train()
predictor = predictor.to(DEVICE)
b = {k: v.to(DEVICE) for k, v in batch.items()}
ctx_d, tgt_d = b["context"], b["target"]
ctx_embed = encoder(ctx_d)
tgt_embed = encoder(tgt_d)
pred = predictor(ctx_embed)
pred, tgt_embed, ctx_embed = (t.float() for t in (pred, tgt_embed, ctx_embed))
if len(pred.shape) < 5:
    pred5, tgt5 = pred.unsqueeze(2), tgt_embed.unsqueeze(2)
else:
    pred5, tgt5 = pred, tgt_embed
loss_dict = vicreg_loss_bcs(pred5, tgt5, sim_coeff=cfg.train.sim_coeff, bcs_coeff=cfg.train.bcs_coeff,
                            num_slices=cfg.train.num_slices,
                            pool_std_coeff=cfg.train.pool_std_coeff,
                            pool_std_target=cfg.train.pool_std_target,
                            pool_cov_coeff=cfg.train.pool_cov_coeff)
total = loss_dict["loss"]
if cfg.train.flip_inv_coeff > 0:
    g = int(torch.randint(1, 8, ()))
    flip_embed = encoder(active_matter_d4(ctx_d, g)).float()
    p = ctx_embed.flatten(2).mean(-1)
    p_flip = flip_embed.flatten(2).mean(-1)
    flip_loss = F.mse_loss(p_flip, p) / (p.var(0).mean().detach() + 1e-4)
    total = total + cfg.train.flip_inv_coeff * flip_loss
    loss_dict['flip_inv_loss'] = flip_loss
total.backward()
n_grads = sum(1 for q in encoder.parameters() if q.grad is not None)
n_params = sum(1 for _ in encoder.parameters())
assert n_grads == n_params, f"only {n_grads}/{n_params} encoder params got gradients"
print("6. step OK: loss", float(total), "bcs", float(loss_dict['bcs_loss']),
      "pool_std", float(loss_dict['pool_std_loss']), "pool_cov", float(loss_dict['pool_cov_loss']))
print("ALL SMOKE CHECKS PASSED")
