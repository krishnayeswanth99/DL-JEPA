import argparse
from pathlib import Path
from omegaconf import OmegaConf

from .train import Trainer
from .utils.hydra import compose

class JepaTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        ctx_embed = encoder(batch['context'])
        tgt_embed = encoder(batch['target'])
        pred = predictor(ctx_embed)

        # Losses that need the context embedding too (e.g. SACReg slowness)
        # declare it via uses_ctx; everything else keeps the original call.
        if getattr(loss_fn, 'uses_ctx', False):
            loss_dict = loss_fn(pred, tgt_embed, ctx_embed)
        elif len(pred.shape) < 5:
            loss_dict = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2))
        else:
            loss_dict = loss_fn(pred, tgt_embed)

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

    # Seed everything with 42 (model init, data shuffling, loss shuffling, dataloader workers).
    import random
    import numpy as np
    import torch
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)  # also seeds all CUDA devices

    # Reproducibility record: log the seed (fixed 42 above; cudnn runs in
    # benchmark mode, so bitwise determinism is not enforced — runs with the
    # same seed are statistically equivalent, not bit-identical).
    print(f"seed: 42 (random/numpy/torch, dataloader workers derive from torch.initial_seed())")

    print(OmegaConf.to_yaml(cfg, resolve=True))

    trainer = JepaTrainer(cfg)
    trainer.train()