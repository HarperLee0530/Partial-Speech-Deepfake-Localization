"""Real-cache smoke test and speed estimate for pilot A/B."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .common import configured_seed, read_json, resolve_device, save_json
from .losses import training_loss
from .pilot_model import PilotModel, parameter_breakdown
from .pilot_train import dataset, validate_cache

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
    data = dataset(args.cache, "train", args.seed)
    validate_cache(data, "train", config)
    view = TrainingView(data, clean_only=False)
    view.epoch = 1
    batch = fine_collate([view[index] for index in range(8)])
    initial, results = {}, {}
    for method in ("A", "B"):
        configured_seed(args.seed, args.threads)
        model = PilotModel(method, args.seed).to(args.device).eval()
        with torch.inference_mode():
            final, _ = model(batch)
        initial[method] = final.detach().cpu()
    torch.testing.assert_close(initial["A"], initial["B"], rtol=1e-5, atol=1e-5)

    for method in ("A", "B"):
        configured_seed(args.seed, args.threads)
        model = PilotModel(method, args.seed).to(args.device).train()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["training"]["learning_rate"]),
            weight_decay=float(config["training"]["weight_decay"]),
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            final, outputs = model(batch)
            loss, parts = training_loss(
                final, outputs, batch, args.device, config["losses"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        results[method] = {
            "parameter_breakdown": parameter_breakdown(model),
            "two_update_seconds": elapsed,
            "estimated_train_epoch_seconds": (
                elapsed / 2 * ((len(data) + 7) // 8)
            ),
            "peak_reserved_mib": (
                torch.cuda.max_memory_reserved() / 2**20
                if torch.cuda.is_available()
                else 0
            ),
            "losses": losses,
            "loss_components": parts,
        }
    result = {
        "status": "passed",
        "initial_prediction_equivalence": True,
        "recordings": len(data),
        "batch_size": len(batch["uids"]),
        "updates_per_epoch": (len(data) + 7) // 8,
        "methods": results,
    }
    save_json(args.output / "pilot_smoke.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()

