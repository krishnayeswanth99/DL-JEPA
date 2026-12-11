"""Train the four-frame active_matter JEPA with SVReg and optional clip-level SVReg."""

import argparse
from functools import partial
from itertools import chain
import math
from pathlib import Path
import signal
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, default_collate


REQUEUE = 75
REQUESTED_STOP = False


def request_stop(_signal, _frame):
    global REQUESTED_STOP
    REQUESTED_STOP = True


def stopping(stop_file):
    return REQUESTED_STOP or (stop_file is not None and stop_file.exists())


def svreg_penalty(projected_variance):
    std = (projected_variance + 1e-4).sqrt()
    return F.relu(1.0 - std).square().mean()


def svreg_loss(prediction, target, *, prediction_weight, svreg_weight, num_slices, clip_weight=0.0):
    # Each row is one spatial/temporal position of the encoder's target map.
    features = target.movedim(1, -1).flatten(0, -2).float()
    directions = F.normalize(
        torch.randn(features.shape[1], num_slices, device=features.device), dim=0
    )
    penalty = svreg_penalty((features @ directions).var(dim=0, correction=0))
    prediction_error = F.mse_loss(prediction.float(), target.float())
    result = {
        "loss": prediction_weight * prediction_error + svreg_weight * penalty,
        "prediction_mse": prediction_error,
        "svreg": penalty,
    }
    if clip_weight:
        clip_features = target.float().flatten(2).mean(dim=2)
        clip_penalty = svreg_penalty((clip_features @ directions).var(dim=0, correction=0))
        result["loss"] = result["loss"] + clip_weight * clip_penalty
        result["clip_svreg"] = clip_penalty
    return result


def collate_frames(samples):
    return default_collate([{key: sample[key] for key in ("context", "target")} for sample in samples])


class EpochBatchSampler:
    """Shuffle the same way at restart and skip batches already checkpointed."""

    def __init__(self, size, batch_size, seed):
        self.size = size
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.start_batch = 0

    def __len__(self):
        return self.size // self.batch_size - self.start_batch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist()
        for batch in range(self.start_batch, self.size // self.batch_size):
            start = batch * self.batch_size
            yield order[start : start + self.batch_size]


def save_atomic(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_metrics(result):
    values = torch.stack([value.detach() for value in result.values()])
    if not values.isfinite().all().item():
        raise RuntimeError(f"Non-finite metrics: {values.tolist()}")
    return values.cpu()


def frame_loss(batch, trainer, components, criterion, noise_std):
    for key, tensor in batch.items():
        tensor = tensor.to("cuda", non_blocking=True)
        if noise_std:
            tensor = tensor + noise_std * torch.randn_like(tensor)
        batch[key] = tensor
    return trainer.pred_fn(batch, components, criterion)[1]


@torch.inference_mode()
def validate(loader, trainer, components, criterion, noise_std, stop_file, metric_count):
    for component in components:
        component.eval()
    totals = torch.zeros(metric_count)
    samples = 0
    with torch.random.fork_rng(devices=[0]):
        torch.cuda.manual_seed(2026)
        for batch in loader:
            if stopping(stop_file):
                return None
            size = len(batch["context"])
            totals += cpu_metrics(frame_loss(batch, trainer, components, criterion, noise_std)) * size
            samples += size
    return (totals / samples).tolist()


def run(args):
    from omegaconf import OmegaConf
    from physics_jepa.train_jepa import JepaTrainer
    from physics_jepa.utils.hydra import compose
    from physics_jepa.utils.model_utils import CosineLRScheduler

    if torch.cuda.device_count() != 1:
        raise RuntimeError("SVReg uses exactly one visible CUDA GPU.")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(args.workers, 4))

    cfg = compose(args.config, [f"train.num_epochs={args.epochs}", "train.run_name=svreg"])
    if (
        cfg.dataset.name != "active_matter"
        or cfg.dataset.num_frames != 4
        or cfg.model.objective != "jepa"
        or cfg.train.include_labels
        or cfg.train.distributed
        or cfg.model.get("loss") is not None
        or cfg.train.get("encoder_path")
        or cfg.train.get("predictor_path")
    ):
        raise ValueError("Use the from-scratch, unlabeled, four-frame active_matter JEPA config.")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.run_dir / "run.yaml"
    run_settings = {
        "course_config": OmegaConf.to_container(cfg, resolve=True),
        "svreg_weight": args.weight,
        "num_slices": args.slices,
        "std_floor": 1.0,
        "seed": args.seed,
        "workers": args.workers,
        "precision": "float32",
        "svreg_on": "target encoder features, with batch and spatial positions pooled",
        "paper": "https://arxiv.org/abs/2611.35007",
    }
    metric_names = "loss/prediction/SVReg"
    metric_count = 3
    if args.clip_weight:
        run_settings["clip_svreg_weight"] = args.clip_weight
        metric_names += "/clip-SVReg"
        metric_count += 1
    run_config = OmegaConf.to_yaml(OmegaConf.create(run_settings))
    if config_path.exists():
        if config_path.read_text() != run_config:
            raise RuntimeError(f"Configuration differs from the existing run in {args.run_dir}.")
    else:
        temporary = config_path.with_suffix(".tmp")
        temporary.write_text(run_config)
        temporary.replace(config_path)

    trainer = JepaTrainer(cfg)
    train_data = trainer.train_loader.dataset
    val_data = trainer.val_loader.dataset
    train_data.noise_std = val_data.noise_std = 0.0
    loader_options = {
        "num_workers": args.workers,
        "persistent_workers": True,
        "pin_memory": True,
        "prefetch_factor": 2,
        "collate_fn": collate_frames,
    }
    sampler = EpochBatchSampler(len(train_data), cfg.train.batch_size, args.seed)
    train_loader = DataLoader(
        train_data, batch_sampler=sampler, generator=torch.Generator().manual_seed(args.seed),
        **loader_options,
    )
    val_loader = DataLoader(
        val_data, batch_size=cfg.train.batch_size, generator=torch.Generator().manual_seed(args.seed + 1),
        **loader_options,
    )
    batches = len(sampler)
    accum = trainer.set_up_gradient_accumulation()
    updates_per_epoch = (batches + accum - 1) // accum
    components, _ = trainer.get_model_components()
    encoder, predictor = components
    optimizer = torch.optim.AdamW(
        chain(encoder.parameters(), predictor.parameters()),
        lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, betas=(0.9, 0.95),
    )
    scheduler = CosineLRScheduler(
        optimizer, base_value=cfg.train.lr, final_value=cfg.train.min_lr,
        steps=args.epochs * updates_per_epoch,
    )
    criterion = partial(
        svreg_loss, prediction_weight=cfg.train.sim_coeff,
        svreg_weight=args.weight, num_slices=args.slices, clip_weight=args.clip_weight,
    )

    checkpoint = args.run_dir / "latest.pt"
    start_epoch, start_batch = 0, 0
    sums = torch.zeros(metric_count)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        encoder.load_state_dict(state["encoder"])
        predictor.load_state_dict(state["predictor"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start_epoch, start_batch = state["epoch"], state["batch"]
        sums = state["metric_sums"]
        del state
        print(f"Resumed epoch {start_epoch + 1}, next batch {start_batch + 1}, optimizer update {scheduler.idx}")

    def checkpoint_at(epoch, batch, metrics):
        save_atomic(
            {
                "epoch": epoch, "batch": batch, "metric_sums": metrics,
                "encoder": encoder.state_dict(), "predictor": predictor.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            },
            checkpoint,
        )

    print(f"SVReg on {torch.cuda.get_device_name(0)}. Seed {args.seed}, weight {args.weight}, "
          f"clip weight {args.clip_weight}, "
          f"{args.slices} slices, {batches} batches/epoch, accumulation {accum}.")
    for epoch in range(start_epoch, args.epochs):
        sampler.epoch = epoch
        sampler.start_batch = start_batch
        for component in components:
            component.train()
        optimizer.zero_grad(set_to_none=True)
        interval_started = time.perf_counter()
        for batch_index, batch in enumerate(train_loader, start=start_batch):
            loss = frame_loss(batch, trainer, components, criterion, cfg.train.noise_std)
            group_start = batch_index // accum * accum
            group_size = min(accum, batches - group_start)
            (loss["loss"] / group_size).backward()
            metrics = cpu_metrics(loss)
            sums += metrics
            done = batch_index + 1
            if done % accum == 0 or done == batches:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                stop = stopping(args.stop_file)
                if scheduler.idx % 4 == 0 or stop or done == batches:
                    checkpoint_at(epoch, done, sums)
                if stop:
                    return REQUEUE
            if done == 1 or done % cfg.train.report_every == 0:
                print(f"Epoch {epoch + 1}/{args.epochs}, batch {done}/{batches}, "
                      f"{metric_names} {metrics.tolist()}, "
                      f"interval seconds {time.perf_counter() - interval_started:.1f}, "
                      f"peak GPU GiB {torch.cuda.max_memory_allocated() / 2**30:.2f}")
                interval_started = time.perf_counter()

        val = validate(val_loader, trainer, components, criterion, cfg.train.noise_std, args.stop_file, metric_count)
        if val is None:
            return REQUEUE
        print(f"Epoch {epoch + 1} train mean {(sums / batches).tolist()}, validation mean {val}")
        if (epoch + 1) % cfg.train.save_every == 0 or epoch + 1 == args.epochs:
            save_atomic(encoder.state_dict(), args.run_dir / f"encoder-epoch-{epoch + 1:02d}.pt")
        start_batch = 0
        sums = torch.zeros(metric_count)
        checkpoint_at(epoch + 1, 0, sums)
        if stopping(args.stop_file) and epoch + 1 < args.epochs:
            return REQUEUE

    print(f"SVReg complete. Backbones and restart checkpoint in {args.run_dir}.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight", type=float, default=40.0)
    parser.add_argument("--clip-weight", type=float, default=0.0,
                        help="add SVReg on spatially averaged target clips with this weight")
    parser.add_argument("--slices", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.slices, args.workers) < 1 or args.weight <= 0:
        parser.error("epochs, slices, workers, and weight must be positive")
    if not math.isfinite(args.clip_weight) or args.clip_weight < 0:
        parser.error("clip weight must be finite and non-negative")
    signal.signal(signal.SIGUSR1, request_stop)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
