"""Controlled paired inference-latency measurement after all training is frozen."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .common import configured_seed, read_json, resolve_device, save_json
from .pilot_model import PilotModel
from .pilot_train import dataset

from cnn_ps.finetune import fine_collate


def load_model(method, seed, config, checkpoint, device):
    model = PilotModel(
        method,
        seed,
        width=int(config["methods"][method]["width"]),
        heads=int(config["methods"][method]["heads"]),
        radius=int(config["methods"][method]["local_radius_tokens"]),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def timed_pass(model, batches, device):
    if device == "cuda":
        torch.cuda.synchronize()
    per_batch = []
    for batch in batches:
        start = time.perf_counter()
        model(batch)
        if device == "cuda":
            torch.cuda.synchronize()
        per_batch.append((time.perf_counter() - start) * 1000)
    return per_batch


def summary(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "samples": int(array.size),
        "median_ms": float(np.median(array)),
        "mean_ms": float(np.mean(array)),
        "p10_ms": float(np.quantile(array, 0.1)),
        "p90_ms": float(np.quantile(array, 0.9)),
        "p95_ms": float(np.quantile(array, 0.95)),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    config = read_json(args.config)
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    data = dataset(args.cache, "dev", seeds[0])
    batches = [
        fine_collate([data.get_record(index, 0) for index in range(start, min(start + args.batch_size, len(data)))])
        for start in range(0, min(len(data), args.batch_size * 16), args.batch_size)
    ]
    results = {}
    raw = {}
    for seed in seeds:
        models = {
            method: load_model(
                method,
                seed,
                config,
                args.output / f"{method}_{seed}" / "best.pt",
                args.device,
            )
            for method in ("B0", "B1")
        }
        for model in models.values():
            for _ in range(3):
                timed_pass(model, batches[:2], args.device)
        raw_by_method = {"B0": [], "B1": []}
        for repeat in range(args.repeats):
            order = ("B0", "B1") if repeat % 2 == 0 else ("B1", "B0")
            for method in order:
                raw_by_method[method].extend(
                    timed_pass(models[method], batches, args.device)
                )
        results[str(seed)] = {
            method: summary(values)
            for method, values in raw_by_method.items()
        }
        results[str(seed)]["B1_minus_B0_median_ms"] = (
            results[str(seed)]["B1"]["median_ms"]
            - results[str(seed)]["B0"]["median_ms"]
        )
        raw[str(seed)] = raw_by_method
    save_json(
        args.output / "latency.json",
        {
            "schema": "ps20_csrpb_latency_v1",
            "device": args.device,
            "batch_size": args.batch_size,
            "repeats": args.repeats,
            "warmup_passes_per_model": 3,
            "alternating_order": True,
            "cuda_synchronize": args.device == "cuda",
            "threads": args.threads,
            "includes": "CPU tensor transfer, frozen-cache G2, CNN-BiGRU, and B/B1 attention",
            "excludes": "WavLM waveform extraction, audio file I/O, and metric decoding",
            "results": results,
            "raw": raw,
        },
    )
    print(results, flush=True)


if __name__ == "__main__":
    main()
