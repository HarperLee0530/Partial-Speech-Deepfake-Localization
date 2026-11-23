"""Real-cache smoke test and training-speed calibration."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .common import configured_seed, read_json, resolve_device, save_json
from .losses import training_loss
from .model import PS20Model
from .train import ARMS, _dataset, validate_cache

from cnn_ps.finetune import fine_collate
from cnn_ps.train_wavlm_multilayer import TrainingView


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    args.config, args.cache, args.output = map(
        Path, (args.config.resolve(), args.cache.resolve(), args.output.resolve())
    )
    config = read_json(args.config)
    configured_seed(args.seed, args.threads)
    data = _dataset(args.cache, "train", args.seed)
    validate_cache(data, "train", config)
    view = TrainingView(data, clean_only=False)
    view.epoch = 1
    batch = fine_collate([view[index] for index in range(8)])
    initial = {}
    timings = {}
    for arm in ARMS:
        configured_seed(args.seed, args.threads)
        model = PS20Model(arm, args.seed).to(args.device).eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            final, outputs = model(batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings[arm] = time.perf_counter() - start
        if not torch.isfinite(final).all():
            raise ValueError(f"{arm}: nonfinite inference output")
        initial[arm] = final.detach().float().cpu()

    for arm in ("E2", "E3"):
        torch.testing.assert_close(
            initial[arm], initial["A0"], rtol=1e-5, atol=1e-5
        )

    configured_seed(args.seed, args.threads)
    model = PS20Model("E3", args.seed).to(args.device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    start = time.perf_counter()
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        final, outputs = model(batch)
        loss, parts = training_loss(
            final,
            outputs,
            batch,
            args.device,
            config["arms"]["E3"]["losses"],
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    result = {
        "status": "passed",
        "device": args.device,
        "recordings": len(data),
        "batch_size": len(batch["uids"]),
        "updates_per_epoch": (len(data) + 7) // 8,
        "initial_prediction_equivalence": True,
        "single_batch_inference_seconds": timings,
        "two_update_seconds": train_seconds,
        "estimated_epoch_seconds": (
            train_seconds / 2 * ((len(data) + 7) // 8)
        ),
        "losses": losses,
        "loss_components": parts,
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved() / 2**20
            if torch.cuda.is_available()
            else 0
        ),
    }
    save_json(args.output / "smoke.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()

