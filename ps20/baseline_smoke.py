"""Real-cache smoke test for the M, W0, and G2 backbones."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .baseline_model import PureBaselineModel, parameter_breakdown
from .baseline_train import dataset, validate_cache
from .common import configured_seed, read_json, resolve_device, save_json
from .losses import training_loss_20_only

from cnn_ps.finetune import fine_collate
from cnn_ps.train_wavlm_multilayer import TrainingView


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    config = read_json(args.config)
    result = {}
    for method in ("M", "W0", "G2"):
        configured_seed(args.seed, args.threads)
        data = dataset(args.cache, "train", args.seed, method)
        validate_cache(data, "train", config)
        view = TrainingView(data, clean_only=False)
        view.epoch = 1
        batch = fine_collate([view[index] for index in range(8)])
        model = PureBaselineModel(method, args.seed).to(args.device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        start = time.perf_counter()
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            final, outputs = model(batch)
            loss, parts = training_loss_20_only(final, outputs, batch, args.device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        result[method] = {
            "parameters": parameter_breakdown(model),
            "two_update_seconds": time.perf_counter() - start,
            "losses": losses,
            "loss_components": parts,
        }
    save_json(args.output / "baseline_smoke.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()

