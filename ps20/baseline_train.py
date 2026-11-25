"""Train the two pure 20ms-only feature baselines."""
from __future__ import annotations

import argparse
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .baseline_model import PureBaselineModel, parameter_breakdown
from .common import (
    REPO,
    code_hashes,
    configured_seed,
    environment_summary,
    manifest_hash,
    read_json,
    resolve_device,
    save_json,
    sha256,
    state_digest,
)
from .losses import training_loss_20_only

from cnn_ps.dual_features import FeatureData
from cnn_ps.finetune import fine_collate
from cnn_ps.metrics20 import evaluate_dev
from cnn_ps.report_native20 import evaluate_report
from cnn_ps.train_wavlm_multilayer import TrainingView, is_better, model_config
from cnn_ps.wavlm_multilayer import MultiLayerData


METHODS = ("M", "W0", "G2")


def dataset(cache, split, seed, method):
    if method == "M":
        return FeatureData(
            cache / "reference" / split,
            split=split,
            seed=seed,
            config=model_config(),
            verify_hashes=True,
        )
    return MultiLayerData(
        cache / "reference" / split,
        cache / "layers" / split,
        arm="fusion6_9_12",
        split=split,
        seed=seed,
        config=model_config(),
        verify_hashes=True,
    )


def validate_cache(data, split, config):
    sample = read_json(REPO / config["data"]["audit_path"])[split]
    reference = read_json(data.folder / "complete.json")
    if len(data) != sample["recordings"]:
        raise ValueError(f"{split}: recording count differs from sample")
    if manifest_hash(data.uids) != sample["uid_order_sha256"]:
        raise ValueError(f"{split}: UID order differs from sample")
    if reference["labels20_sha256"] != sample["labels20_sha256"]:
        raise ValueError(f"{split}: 20ms labels differ from sample")
    if data.channels != (3 if split == "train" else 1):
        raise ValueError(f"{split}: channel count differs from protocol")
    if hasattr(data, "ssl_metadata"):
        if data.ssl_metadata["model_sha256"] != config["base"]["wavlm_sha256"]:
            raise ValueError("Unexpected frozen WavLM weights")
        if data.ssl_metadata["revision"] != config["base"]["wavlm_revision"]:
            raise ValueError("Unexpected frozen WavLM revision")


@torch.inference_mode()
def infer_dev(model, data, device):
    model.eval()
    rows, losses = [], []
    for batch in DataLoader(data, batch_size=1, collate_fn=fine_collate):
        final, outputs = model(batch)
        loss, _ = training_loss_20_only(final, outputs, batch, device)
        losses.append(float(loss))
        uid = batch["uids"][0]
        count = int(batch["lengths20"][0])
        rows.append(
            {
                "uid": uid,
                "labels20": data.fine[uid],
                "scores20": final[0, :count].float().cpu().numpy().copy(),
                "duration": float(batch["durations"][0]),
            }
        )
    return rows, float(np.mean(losses))


def save_model(path, model, optimizer, loader_generator, history, best, epoch):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            },
            "optimizer": optimizer.state_dict(),
            "loader_rng": loader_generator.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "history": history,
            "best": best,
        },
        temporary,
    )
    temporary.replace(path)


def train(args, model, train_data, dev_data, config):
    run = args.output / f"{args.method}_{args.seed}"
    if (run / "complete.json").is_file():
        return read_json(run / "complete.json")
    run.mkdir(parents=True, exist_ok=True)
    epochs_dir = run / "epochs"
    epochs_dir.mkdir(exist_ok=True)
    view = TrainingView(train_data, clean_only=False)
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        view,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=fine_collate,
        generator=loader_generator,
    )
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    protocol = {
        "schema": "ps20_pure_baseline_v1",
        "method": args.method,
        "method_name": config["methods"][args.method]["name"],
        "loss": "native20 BCE + boundary + consistency; no 160ms loss",
        "loss_coefficients": {"main20": 1.0, "boundary": 0.1, "consistency": 0.05},
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_recordings": len(train_data),
        "dev_recordings": len(dev_data),
        "train_uid_sha256": manifest_hash(train_data.uids),
        "dev_uid_sha256": manifest_hash(dev_data.uids),
        "train_cache_sha256": sha256(train_data.folder / "complete.json"),
        "dev_cache_sha256": sha256(dev_data.folder / "complete.json"),
        "initial_model_sha256": state_digest(model),
        "parameter_breakdown": parameter_breakdown(model),
        "selection": "DEV duration FPR<=5%; max Event-F1@IoU0.5; earliest tie",
        "eval_read": False,
        "code_sha256": code_hashes(),
        "environment": environment_summary(),
    }
    protocol_path = run / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Existing run has different protocol provenance")
    save_json(protocol_path, protocol)
    history, best, first = [], None, 0
    completed = sorted(epochs_dir.glob("epoch_*.pt"))
    if completed:
        stored = torch.load(completed[-1], map_location="cpu", weights_only=False)
        model.load_state_dict(stored["model_state_dict"])
        optimizer.load_state_dict(stored["optimizer"])
        loader_generator.set_state(stored["loader_rng"])
        torch.set_rng_state(stored["cpu_rng"])
        if torch.cuda.is_available() and stored["cuda_rng"] is not None:
            torch.cuda.set_rng_state(stored["cuda_rng"])
        random.setstate(stored["python_rng"])
        np.random.set_state(stored["numpy_rng"])
        history, best, first = stored["history"], stored["best"], stored["epoch"] + 1
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for epoch in range(first, args.epochs + 1):
        tick = time.monotonic()
        losses, parts_all = [], []
        view.epoch = epoch
        if epoch:
            model.train()
            for index, batch in enumerate(loader, 1):
                optimizer.zero_grad(set_to_none=True)
                final, outputs = model(batch)
                loss, parts = training_loss_20_only(final, outputs, batch, args.device)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 5.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
                parts_all.append(parts)
                if index == 1 or index % 50 == 0 or index == len(loader):
                    save_json(
                        run / "progress.json",
                        {"phase": "training", "method": args.method, "seed": args.seed,
                         "epoch": epoch, "batch": index, "batches": len(loader),
                         "loss": losses[-1], "pid": os.getpid()},
                    )
        rows, dev_loss = infer_dev(model, dev_data, args.device)
        selection = evaluate_dev(rows, max_real_fpr=float(config["selection"]["max_real_fpr"]))
        selection.pop("selection_score_j_percent", None)
        if selection["real_fpr_percent"] > 5 + 1e-10:
            raise AssertionError("DEV FPR budget exceeded")
        metrics = evaluate_report(rows, threshold=float(selection["threshold"]))
        value = float(metrics["event_f1_iou05_percent"])
        selected = {
            "epoch": epoch,
            "threshold": float(selection["threshold"]),
            "event_f1_iou05_percent": value,
            "real_fpr_percent": float(metrics["real_duration_fpr_percent"]),
        }
        if is_better(value, best):
            best = selected
        row = {
            **selected,
            "train_loss": float(np.mean(losses)) if losses else None,
            "dev_loss": dev_loss,
            "loss_components": (
                {name: float(np.mean([x[name] for x in parts_all])) for name in parts_all[0]}
                if parts_all else {}
            ),
            "dev_precision_percent": metrics["event_precision_percent"],
            "dev_recall_percent": metrics["event_recall_percent"],
            "frame_f1_percent": metrics["frame_f1_percent"],
            "fully_genuine_false_alarm_rate_percent": metrics["fully_genuine"][
                "false_alarm_recording_rate_percent"
            ],
            "unmatched_fp_events": metrics["event_counts"]["unmatched_predictions"],
            "train_seconds": time.monotonic() - tick,
            "cuda_peak_reserved_mib": (
                torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0
            ),
        }
        history.append(row)
        save_json(run / "history.json", history)
        save_json(epochs_dir / f"epoch_{epoch:02d}_dev_metrics.json", metrics)
        save_model(
            epochs_dir / f"epoch_{epoch:02d}.pt",
            model,
            optimizer,
            loader_generator,
            history,
            best,
            epoch,
        )
        print({"method": args.method, "seed": args.seed, **row}, flush=True)
    chosen = torch.load(epochs_dir / f"epoch_{best['epoch']:02d}.pt", map_location="cpu", weights_only=False)
    best_payload = {
        "schema": "ps20_pure_baseline_checkpoint_v1",
        "method": args.method,
        "seed": args.seed,
        "model_state_dict": chosen["model_state_dict"],
        "protocol": protocol,
        **best,
    }
    temporary = run / "best.pt.tmp"
    torch.save(best_payload, temporary)
    temporary.replace(run / "best.pt")
    complete = {
        **best,
        "status": "complete",
        "method": args.method,
        "seed": args.seed,
        "trained_epochs": args.epochs,
        "checkpoint_sha256": sha256(run / "best.pt"),
        "protocol_sha256": sha256(protocol_path),
        "history_sha256": sha256(run / "history.json"),
        "parameter_breakdown": protocol["parameter_breakdown"],
        "total_seconds": time.monotonic() - started,
        "gpu_peak_reserved_mib": (
            torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0
        ),
        "eval_read": False,
    }
    save_json(run / "complete.json", complete)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.config, args.cache, args.output = map(
        Path, (args.config.resolve(), args.cache.resolve(), args.output.resolve())
    )
    args.device = resolve_device(args.device)
    config = read_json(args.config)
    args.epochs = int(config["training"]["epochs"]) if args.epochs is None else args.epochs
    if args.epochs != config["training"]["epochs"]:
        raise ValueError("Epoch count differs from config")
    configured_seed(args.seed, args.threads)
    if args.method == "M":
        train_data = dataset(args.cache, "train", args.seed, args.method)
        dev_data = dataset(args.cache, "dev", args.seed, args.method)
    else:
        train_data = dataset(args.cache, "train", args.seed, args.method)
        dev_data = dataset(args.cache, "dev", args.seed, args.method)
    validate_cache(train_data, "train", config)
    validate_cache(dev_data, "dev", config)
    if set(train_data.uids) & set(dev_data.uids):
        raise ValueError("TRAIN/DEV overlap")
    model = PureBaselineModel(args.method, args.seed).to(args.device)
    try:
        print(train(args, model, train_data, dev_data, config), flush=True)
    except BaseException:
        save_json(args.output / f"{args.method}_{args.seed}" / "failure.json", {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()

