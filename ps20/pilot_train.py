"""Train one matched A/B pilot method without opening EVAL."""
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
from .losses import training_loss
from .pilot_model import PilotModel, parameter_breakdown

from cnn_ps.finetune import fine_collate
from cnn_ps.metrics20 import evaluate_dev
from cnn_ps.report_native20 import evaluate_report
from cnn_ps.train_wavlm_multilayer import TrainingView, is_better
from cnn_ps.wavlm_multilayer import MultiLayerData


METHODS = ("A", "B", "B0", "B1")


def dataset(cache, split, seed):
    return MultiLayerData(
        cache / "reference" / split,
        cache / "layers" / split,
        arm="fusion6_9_12",
        split=split,
        seed=seed,
        config=__import__(
            "cnn_ps.train_wavlm_multilayer", fromlist=["model_config"]
        ).model_config(),
        verify_hashes=True,
    )


def validate_cache(data, split, config):
    sample = read_json(REPO / config["data"]["audit_path"])[split]
    reference = read_json(data.folder / "complete.json")
    ssl = data.ssl_metadata
    if len(data) != sample["recordings"]:
        raise ValueError(f"{split}: count differs from fixed sample")
    if manifest_hash(data.uids) != sample["uid_order_sha256"]:
        raise ValueError(f"{split}: UID order differs from fixed sample")
    if reference["labels20_sha256"] != sample["labels20_sha256"]:
        raise ValueError(f"{split}: 20ms labels differ from fixed sample")
    if sample["labels160_derived_sha256"] not in reference["labels160_source_sha256"].values():
        raise ValueError(f"{split}: 160ms labels were not derived from the sample")
    if ssl["model_sha256"] != config["base"]["wavlm_sha256"]:
        raise ValueError("Unexpected frozen WavLM weights")
    if ssl["revision"] != config["base"]["wavlm_revision"]:
        raise ValueError("Unexpected frozen WavLM revision")


@torch.inference_mode()
def infer_dev(model, data, device, losses_config):
    model.eval()
    rows, losses = [], []
    for batch in DataLoader(
        data, batch_size=1, shuffle=False, num_workers=0, collate_fn=fine_collate
    ):
        final, outputs = model(batch)
        loss, _ = training_loss(
            final,
            outputs,
            batch,
            device,
            losses_config,
        )
        losses.append(float(loss))
        uid = batch["uids"][0]
        count = int(batch["lengths20"][0])
        rows.append(
            {
                "uid": uid,
                "duration": float(batch["durations"][0]),
                "labels20": data.fine[uid],
                "scores20": final[0, :count].float().cpu().numpy().copy(),
            }
        )
    return rows, float(np.mean(losses)) if losses else None


def _atomic_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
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
        "schema": "ps20_pilot_checkpoint_v1",
        "method": args.method,
        "method_name": config["methods"][args.method]["name"],
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "updates_per_epoch": len(loader),
        "method_config": config["methods"][args.method],
        "losses": config["losses"],
        "optimizer": "AdamW",
        "learning_rate": float(config["training"]["learning_rate"]),
        "weight_decay": float(config["training"]["weight_decay"]),
        "gradient_clip": float(config["training"]["gradient_clip"]),
        "train_recordings": len(train_data),
        "dev_recordings": len(dev_data),
        "train_uid_sha256": manifest_hash(train_data.uids),
        "dev_uid_sha256": manifest_hash(dev_data.uids),
        "train_cache_sha256": sha256(train_data.folder / "complete.json"),
        "dev_cache_sha256": sha256(dev_data.folder / "complete.json"),
        "train_ssl": train_data.ssl_metadata,
        "dev_ssl": dev_data.ssl_metadata,
        "initial_model_sha256": state_digest(model),
        "parameter_breakdown": parameter_breakdown(model),
        "selection": "DEV duration FPR<=5%; max Event-F1@IoU0.5; earliest tie",
        "eval_read": False,
        "code_sha256": code_hashes(),
        "pilot_code_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in ("pilot_model.py", "pilot_train.py", "losses.py")
        },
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

    started = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(first, args.epochs + 1):
        tick = time.monotonic()
        losses, components = [], []
        view.epoch = epoch
        if epoch:
            model.train()
            for batch_index, batch in enumerate(loader, 1):
                optimizer.zero_grad(set_to_none=True)
                final, outputs = model(batch)
                loss, parts = training_loss(
                    final, outputs, batch, args.device, config["losses"]
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    parameters,
                    float(config["training"]["gradient_clip"]),
                    error_if_nonfinite=True,
                )
                optimizer.step()
                losses.append(float(loss.detach()))
                components.append(parts)
                if batch_index == 1 or batch_index % 20 == 0 or batch_index == len(loader):
                    save_json(
                        run / "progress.json",
                        {
                            "phase": "training",
                            "method": args.method,
                            "seed": args.seed,
                            "epoch": epoch,
                            "batch": batch_index,
                            "batches": len(loader),
                            "loss": losses[-1],
                            "pid": os.getpid(),
                        },
                    )
        rows, dev_loss = infer_dev(model, dev_data, args.device, config["losses"])
        selection = evaluate_dev(
            rows, max_real_fpr=float(config["selection"]["max_real_fpr"])
        )
        selection.pop("selection_score_j_percent", None)
        if selection["real_fpr_percent"] > 5 + 1e-10:
            raise AssertionError("DEV duration FPR exceeded 5%")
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
                {
                    name: float(np.mean([item[name] for item in components]))
                    for name in components[0]
                }
                if components
                else {}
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
                torch.cuda.max_memory_reserved() / 2**20
                if torch.cuda.is_available()
                else 0
            ),
        }
        history.append(row)
        save_json(run / "history.json", history)
        save_json(epochs_dir / f"epoch_{epoch:02d}_dev_metrics.json", metrics)
        _atomic_save(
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
            epochs_dir / f"epoch_{epoch:02d}.pt",
        )
        print({"method": args.method, "seed": args.seed, **row}, flush=True)
    selected_payload = torch.load(
        epochs_dir / f"epoch_{best['epoch']:02d}.pt",
        map_location="cpu",
        weights_only=False,
    )
    best_payload = {
        "schema": "ps20_pilot_checkpoint_v1",
        "method": args.method,
        "seed": args.seed,
        "model_state_dict": selected_payload["model_state_dict"],
        "protocol": protocol,
        **best,
    }
    _atomic_save(best_payload, run / "best.pt")
    complete = {
        **best,
        "status": "complete",
        "method": args.method,
        "method_name": protocol["method_name"],
        "seed": args.seed,
        "trained_epochs": args.epochs,
        "checkpoint_sha256": sha256(run / "best.pt"),
        "protocol_sha256": sha256(run / "protocol.json"),
        "history_sha256": sha256(run / "history.json"),
        "parameter_breakdown": protocol["parameter_breakdown"],
        "total_seconds": time.monotonic() - started,
        "gpu_peak_reserved_mib": (
            torch.cuda.max_memory_reserved() / 2**20
            if torch.cuda.is_available()
            else 0.0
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
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.config, args.cache, args.output = map(
        Path, (args.config.resolve(), args.cache.resolve(), args.output.resolve())
    )
    args.device = resolve_device(args.device)
    config = read_json(args.config)
    if args.epochs is None:
        args.epochs = int(config["training"]["epochs"])
    if args.epochs != config["training"]["epochs"]:
        raise ValueError("Epoch count differs from pilot config")
    configured_seed(args.seed, args.threads)
    train_data = dataset(args.cache, "train", args.seed)
    dev_data = dataset(args.cache, "dev", args.seed)
    validate_cache(train_data, "train", config)
    validate_cache(dev_data, "dev", config)
    if set(train_data.uids) & set(dev_data.uids):
        raise ValueError("TRAIN and DEV sample overlap")
    model = PilotModel(args.method, args.seed).to(args.device)
    try:
        print(train(args, model, train_data, dev_data, config), flush=True)
    except BaseException:
        save_json(
            args.output / f"{args.method}_{args.seed}" / "failure.json",
            {"traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()

