import argparse
from pathlib import Path
from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from .train import Trainer
from .model import active_matter_d4
from .utils.hydra import compose

class JepaTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        # Optional bf16 autocast for the networks only; the loss below stays in fp32 (off by default).
        with torch.autocast(batch['context'].device.type, dtype=torch.bfloat16,
                            enabled=self.train_cfg.get('bf16', False)):
            ctx_embed = encoder(batch['context'])
            tgt_embed = encoder(batch['target'])
            pred = predictor(ctx_embed)
            # Flip invariance: the pooled embedding (what the probe sees) of a randomly flipped/rotated
            # context should match the original's, since the symmetry leaves alpha and zeta unchanged.
            flip_coeff = self.train_cfg.get('flip_inv_coeff', 0.0)
            if flip_coeff > 0:
                g = int(torch.randint(1, 8, ()))
                flip_embed = encoder(active_matter_d4(batch['context'], g))
        pred, tgt_embed = pred.float(), tgt_embed.float()   # no-op when already fp32

        # Compute loss on projected embeddings
        if "distant_context" in batch:
            distant = batch["distant_context"].to(ctx_embed.device, non_blocking=True)
            if self.train_cfg.get('distant_d4', False):
                # Symmetry-augmented slow pairs (off by default): rotate/reflect the distant window so the
                # Barlow Twins pair differs in both time and orientation; alpha and zeta are unchanged.
                distant = active_matter_d4(distant, int(torch.randint(1, 8, ())))
            distant_embed = encoder(distant)
            loss_dict = loss_fn(pred, tgt_embed, ctx_embed, distant_embed)
        elif getattr(loss_fn, "uses_ctx", False):
            # Losses that need the context embedding too (e.g. Pooled Slow SVReg, SACReg slowness)
            # declare it via uses_ctx; everything else keeps the original call.
            loss_dict = loss_fn(pred, tgt_embed, ctx_embed)
        elif len(pred.shape) < 5:
            loss_dict = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2))
        else:
            loss_dict = loss_fn(pred, tgt_embed)

        if flip_coeff > 0:
            p = ctx_embed.float().flatten(2).mean(-1)            # (B, C)
            p_flip = flip_embed.float().flatten(2).mean(-1)
            # Relative to the batch spread, so shrinking the features cannot satisfy it (0 = invariant, ~2 = unrelated).
            flip_loss = F.mse_loss(p_flip, p) / (p.var(0).mean().detach() + 1e-4)
            loss_dict['flip_inv_loss'] = flip_loss
            loss_dict['loss'] = loss_dict['loss'] + flip_coeff * flip_loss

        return pred, loss_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, default=f"{Path(__file__).parent.parent}/configs/train_grayscott.yml")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--encoder_path", type=str, default=None)
    parser.add_argument("--predictor_path", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    # cfg.train.encoder_path = args.encoder_path
    # cfg.train.predictor_path = args.predictor_path
    
    cfg.model.objective = "jepa"

    # Seed everything with cfg.seed, default 42 (model init, data shuffling, loss shuffling, dataloader workers).
    import random
    import numpy as np
    import torch
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices

    # Reproducibility record: log the seed (set above; cudnn runs in
    # benchmark mode, so bitwise determinism is not enforced — runs with the
    # same seed are statistically equivalent, not bit-identical).
    print(f"seed: {seed} (random/numpy/torch, dataloader workers derive from torch.initial_seed())")

    # Reproducibility record: log the seed (fixed 42 above; cudnn runs in
    # benchmark mode, so bitwise determinism is not enforced — runs with the
    # same seed are statistically equivalent, not bit-identical).
    print(f"seed: 42 (random/numpy/torch, dataloader workers derive from torch.initial_seed())")

    print(OmegaConf.to_yaml(cfg, resolve=True))

    trainer = JepaTrainer(cfg)
    trainer.train()
