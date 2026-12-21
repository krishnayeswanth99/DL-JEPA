"""Run a small checkpoint, resume, and frozen-embedding check on NYU Burst."""

import argparse
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose
from physics_jepa.utils.model_utils import CosineLRScheduler


BATCH_SIZE = 2
CHECKPOINT_STEP = 2
TOTAL_STEPS = 4
EXPORT_WINDOWS = 8
SEED = 42


def window_indices(dataset, count):
    if len(dataset) < count:
        raise ValueError(f"Need {count} windows, found {len(dataset)}.")
    return [index * len(dataset) // count for index in range(count)]


def atomic_checkpoint(state, path):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(trainer, run_dir, resume):
    (encoder, predictor), loss_fn = trainer.get_model_components()
    encoder.train()
    predictor.train()
    config = trainer.train_cfg
    optimizer = torch.optim.AdamW(
        chain(encoder.parameters(), predictor.parameters()),
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )
    scheduler = CosineLRScheduler(
        optimizer,
        base_value=config.lr,
        final_value=config.min_lr,
        steps=TOTAL_STEPS,
    )

    start_step = 0
    if resume:
        state = torch.load(run_dir / "step-2.pt", map_location="cpu", weights_only=True)
        encoder.load_state_dict(state["encoder"])
        predictor.load_state_dict(state["predictor"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step = state["step"]
        optimizer_steps = {int(item["step"].item()) for item in optimizer.state.values()}
        if optimizer_steps != {CHECKPOINT_STEP} or scheduler.idx != CHECKPOINT_STEP or start_step != CHECKPOINT_STEP:
            raise RuntimeError(f"Unexpected resume state: step={start_step}, AdamW={optimizer_steps}, scheduler={scheduler.idx}")
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Restored encoder, predictor, AdamW, scheduler, and RNG at step {start_step}.")

    initial_encoder = next(encoder.parameters()).detach().clone()
    initial_predictor = next(predictor.parameters()).detach().clone()
    end_step = TOTAL_STEPS if resume else CHECKPOINT_STEP
    dataset = trainer.train_loader.dataset
    indices = window_indices(dataset, TOTAL_STEPS * BATCH_SIZE)
    for step in range(start_step, end_step):
        rows = indices[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]
        samples = [dataset[index] for index in rows]
        batch = {key: torch.stack([sample[key] for sample in samples]) for key in ("context", "target")}
        optimizer.zero_grad(set_to_none=True)
        _, losses = trainer.step(batch, [encoder, predictor], loss_fn, trainer.rank)
        loss = losses["loss"]
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at step {step + 1}.")
        loss.backward()
        optimizer.step()
        scheduler.step()
        print(f"Completed optimizer step {step + 1}/{TOTAL_STEPS}, loss={loss.item():.6f}")

    if torch.equal(initial_encoder, next(encoder.parameters())) or torch.equal(
        initial_predictor, next(predictor.parameters())
    ):
        raise RuntimeError("Encoder and predictor must both update during training.")

    path = run_dir / f"step-{end_step}.pt"
    atomic_checkpoint(
        {
            "step": end_step,
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        },
        path,
    )
    print(f"Saved full training checkpoint {path}")


def export(trainer, run_dir):
    (encoder, predictor), _ = trainer.get_model_components()
    del predictor
    state = torch.load(run_dir / "step-4.pt", map_location="cpu", weights_only=True)
    if state["step"] != TOTAL_STEPS:
        raise RuntimeError(f"Expected the resumed checkpoint at step {TOTAL_STEPS}.")
    encoder.load_state_dict(state["encoder"])
    del state
    encoder.eval().requires_grad_(False)
    arrays = {"num_frames": np.array(trainer.cfg.dataset.num_frames)}
    with torch.inference_mode():
        for name, loader in (("train", trainer.train_loader), ("val", trainer.val_loader)):
            dataset = loader.dataset
            indices = window_indices(dataset, EXPORT_WINDOWS)
            features = []
            for start in range(0, len(indices), BATCH_SIZE):
                rows = indices[start : start + BATCH_SIZE]
                windows = torch.stack([dataset[index]["context"] for index in rows]).cuda()
                maps = encoder(windows)
                features.append(maps.flatten(start_dim=2).mean(dim=2).cpu())
            arrays[f"X_{name}"] = torch.cat(features).numpy()
            arrays[f"ids_{name}"] = np.asarray(
                [":".join(map(str, dataset.index[index])) for index in indices]
            )

    path = run_dir / "smoke_embeddings.npz"
    temporary = run_dir / "smoke_embeddings.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    with np.load(temporary, allow_pickle=False) as result:
        expected = (EXPORT_WINDOWS, trainer.cfg.model.dims[-1])
        for split in ("train", "val"):
            embeddings = result[f"X_{split}"]
            if embeddings.shape != expected or not np.isfinite(embeddings).all():
                raise RuntimeError(f"Invalid {split} embeddings of shape {embeddings.shape}.")
            if len(set(result[f"ids_{split}"])) != EXPORT_WINDOWS:
                raise RuntimeError(f"Expected {EXPORT_WINDOWS} unique {split} window IDs.")
            print(f"Verified frozen {split} embeddings with shape {embeddings.shape}.")
    temporary.replace(path)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("initial", "resume", "export"))
    parser.add_argument("config")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Run this check with exactly one visible CUDA GPU.")
    print(f"Phase {args.phase} on {torch.cuda.get_device_name(0)}")
    torch.manual_seed(SEED)
    overrides = ["train.batch_size=2", "train.target_global_batch_size=2"]
    if args.phase == "export":
        overrides.append("train.noise_std=0.0")
    config = compose(args.config, overrides)
    if config.train.include_labels or config.dataset.num_frames != 4 or config.train.distributed:
        raise ValueError("Expected the single-GPU, four-frame, self-supervised course config.")
    trainer = JepaTrainer(config)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "export":
        export(trainer, args.run_dir)
    else:
        train(trainer, args.run_dir, resume=args.phase == "resume")


if __name__ == "__main__":
    main()
