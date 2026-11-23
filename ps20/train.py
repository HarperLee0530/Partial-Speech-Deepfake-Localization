"""Train one PS20 arm and seed. EVAL must not be supplied to this process."""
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
from .model import PS20Model, adapter_fine_digest

from cnn_ps.finetune import fine_collate
from cnn_ps.metrics20 import evaluate_dev
from cnn_ps.train_wavlm_multilayer import TrainingView, is_better
from cnn_ps.wavlm_multilayer import MultiLayerData


ARMS = ("E0", "A0", "S1", "E2", "E3")


def _dataset(cache, split, seed):
    data = MultiLayerData(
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
    return data


def validate_cache(data, split, config):
    reference = read_json(data.folder / "complete.json")
    ssl = data.ssl_metadata
    audit = read_json(REPO / config["data"]["audit_path"])
    expected = audit["splits"][split]
    if reference["labels20_sha256"] != expected["labels20_sha256"]:
        raise ValueError(f"{split}: 20ms label hash differs from experiment data")
    if expected["labels160_derived_sha256"] not in reference["labels160_source_sha256"].values():
        raise ValueError(f"{split}: 160ms coarse labels were not derived from the pinned file")
    if reference["label_encoding"] != (
        "cached labels 1=fake; actual20 NPZ already fake1; "
        "official160 NPY real1 inverted"
    ):
        raise ValueError(f"{split}: unexpected label encoding")
    if ssl["reference_sha256"] != sha256(data.folder / "complete.json"):
        raise ValueError(f"{split}: SSL cache does not belong to reference cache")
    if ssl["model_id"] != "microsoft/wavlm-base-plus":
        raise ValueError("Unexpected WavLM model")
    if ssl["revision"] != config["base"]["wavlm_revision"]:
        raise ValueError("Unexpected WavLM revision")
    if ssl["model_sha256"] != config["base"]["wavlm_sha256"]:
        raise ValueError("Unexpected WavLM weight hash")


@torch.inference_mode()
def infer(model, data, device, collect_weights=False):
    model.eval()
    rows, stored, weights = [], [], []
    for batch in DataLoader(
        data, batch_size=1, shuffle=False, num_workers=0, collate_fn=fine_collate
    ):
        result = model(batch, collect_weights=collect_weights)
        final, outputs, alpha, layer_weights = (
            result if collect_weights else (*result, None, None)
        )
        uid = batch["uids"][0]
        count = int(batch["lengths20"][0])
        score = final[0, :count].float().cpu().numpy().copy()
        if not np.isfinite(score).all():
            raise ValueError(f"{uid}: nonfinite score")
        rows.append(
            {
                "uid": uid,
                "duration": float(batch["durations"][0]),
                "labels20": data.fine[uid],
                "scores20": score,
            }
        )
        stored.append(score)
        if collect_weights:
            valid = batch["fine_weights"][0, :count] > 0
            weights.append(
                alpha[0, :count][valid.to(alpha.device)].float().cpu().numpy().copy()
            )
    return rows, stored, weights


def _checkpoint_state(model, optimizer, loader_generator, history, best, epoch):
    return {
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
    }


def _atomic_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_once(args, model, train_data, dev_data, config):
    run = args.output / f"{args.arm}_{args.seed}"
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
        "schema": "ps20_four_resolution_v1",
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "updates_per_epoch": len(loader),
        "model_config": model.salf.config.to_dict(),
        "adapter_options": model.adapter_options,
        "scale_weighting": (
            "global_softmax" if args.arm == "E2"
            else "per_20ms_mlp_softmax" if args.arm == "E3"
            else None
        ),
        "losses": config["arms"][args.arm]["losses"],
        "optimizer": "AdamW",
        "learning_rate": float(config["training"]["learning_rate"]),
        "weight_decay": float(config["training"]["weight_decay"]),
        "gradient_clip": float(config["training"]["gradient_clip"]),
        "scheduler": None,
        "train_recordings": len(train_data),
        "dev_recordings": len(dev_data),
        "train_uid_sha256": manifest_hash(train_data.uids),
        "dev_uid_sha256": manifest_hash(dev_data.uids),
        "train_cache_sha256": sha256(train_data.folder / "complete.json"),
        "dev_cache_sha256": sha256(dev_data.folder / "complete.json"),
        "train_ssl": train_data.ssl_metadata,
        "dev_ssl": dev_data.ssl_metadata,
        "initial_model_sha256": state_digest(model),
        "shared_salf_sha256": state_digest(model.salf),
        "shared_adapter_fine_sha256": adapter_fine_digest(model),
        "parameter_count": sum(parameter.numel() for parameter in parameters),
        "selection": (
            "DEV genuine-duration FPR<=5%; maximum Event-F1@IoU0.5; "
            "earliest epoch on ties"
        ),
        "eval_read": False,
        "data_profile": "PS train_detector+train_edit; no LPS; no train_review",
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
        losses, components = [], []
        view.epoch = epoch
        if epoch:
            model.train()
            for batch_index, batch in enumerate(loader, 1):
                optimizer.zero_grad(set_to_none=True)
                final, outputs = model(batch)
                loss, parts = training_loss(
                    final,
                    outputs,
                    batch,
                    args.device,
                    config["arms"][args.arm]["losses"],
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
                if batch_index == 1 or batch_index % 50 == 0 or batch_index == len(loader):
                    save_json(
                        run / "progress.json",
                        {
                            "phase": "training",
                            "arm": args.arm,
                            "seed": args.seed,
                            "epoch": epoch,
                            "batch": batch_index,
                            "batches": len(loader),
                            "loss": losses[-1],
                            "pid": os.getpid(),
                        },
                    )
        save_json(
            run / "progress.json",
            {"phase": "dev", "arm": args.arm, "seed": args.seed, "epoch": epoch},
        )
        rows, _, _ = infer(model, dev_data, args.device)
        metrics = evaluate_dev(rows, max_real_fpr=float(config["selection"]["max_real_fpr"]))
        metrics.pop("selection_score_j_percent", None)
        if metrics["real_fpr_percent"] > 5 + 1e-10:
            raise AssertionError("DEV duration FPR exceeds the declared budget")
        value = float(metrics["event_f1_iou05_percent"])
        selected = {
            "epoch": epoch,
            "threshold": float(metrics["threshold"]),
            "event_f1_iou05_percent": value,
            "real_fpr_percent": float(metrics["real_fpr_percent"]),
        }
        if is_better(value, best):
            best = selected
        mean_components = (
            {
                name: float(np.mean([row[name] for row in components]))
                for name in components[0]
            }
            if components
            else {}
        )
        history_row = {
            **selected,
            "loss": float(np.mean(losses)) if losses else None,
            "loss_components": mean_components,
            "train_seconds": time.monotonic() - tick,
            "dev_precision_percent": metrics["event_precision_percent"],
            "dev_recall_percent": metrics["event_recall_percent"],
            "frame_f1_percent": metrics["frame_f1_percent"],
            "fully_genuine_false_alarm_rate_percent": metrics[
                "fully_genuine"
            ]["false_alarm_recording_rate_percent"],
            "unmatched_fp_events": metrics["event_counts"]["unmatched_predictions"],
            "cuda_peak_reserved_mib": (
                torch.cuda.max_memory_reserved() / 2**20
                if torch.cuda.is_available()
                else 0.0
            ),
        }
        history.append(history_row)
        save_json(run / "history.json", history)
        save_json(
            epochs_dir / f"epoch_{epoch:02d}_dev_metrics.json",
            metrics,
        )
        payload = _checkpoint_state(
            model, optimizer, loader_generator, history, best, epoch
        )
        _atomic_save(payload, epochs_dir / f"epoch_{epoch:02d}.pt")
        print({"arm": args.arm, "seed": args.seed, **history_row}, flush=True)

    if best is None:
        raise RuntimeError("No best epoch was selected")
    selected_payload = torch.load(
        epochs_dir / f"epoch_{best['epoch']:02d}.pt",
        map_location="cpu",
        weights_only=False,
    )
    best_payload = {
        "schema": "ps20_four_resolution_checkpoint_v1",
        "arm": args.arm,
        "seed": args.seed,
        "model_state_dict": selected_payload["model_state_dict"],
        "adapter_options": protocol["adapter_options"],
        "model_config": protocol["model_config"],
        "losses": protocol["losses"],
        "protocol": protocol,
        **best,
    }
    _atomic_save(best_payload, run / "best.pt")
    complete = {
        **best,
        "status": "complete",
        "arm": args.arm,
        "seed": args.seed,
        "trained_epochs": args.epochs,
        "updates": args.epochs * len(loader),
        "checkpoint_sha256": sha256(run / "best.pt"),
        "protocol_sha256": sha256(run / "protocol.json"),
        "history_sha256": sha256(run / "history.json"),
        "initial_model_sha256": protocol["initial_model_sha256"],
        "shared_salf_sha256": protocol["shared_salf_sha256"],
        "shared_adapter_fine_sha256": protocol["shared_adapter_fine_sha256"],
        "parameter_count": protocol["parameter_count"],
        "total_seconds": time.monotonic() - started,
        "eval_read": False,
    }
    save_json(run / "complete.json", complete)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.config, args.cache, args.output = map(
        Path, (args.config.resolve(), args.cache.resolve(), args.output.resolve())
    )
    args.device = resolve_device(args.device)
    config = read_json(args.config)
    if config["data"]["uses_lps"] or config["data"]["uses_train_review"]:
        raise ValueError("This experiment is PS-only and excludes train_review")
    if args.epochs != int(config["training"]["epochs"]):
        raise ValueError("Epoch count differs from the frozen experiment config")
    configured_seed(args.seed, args.threads)
    train_data = _dataset(args.cache, "train", args.seed)
    dev_data = _dataset(args.cache, "dev", args.seed)
    validate_cache(train_data, "train", config)
    validate_cache(dev_data, "dev", config)
    if set(train_data.uids) & set(dev_data.uids):
        raise ValueError("TRAIN and DEV UIDs overlap")
    model = PS20Model(args.arm, args.seed).to(args.device)
    try:
        complete = train_once(args, model, train_data, dev_data, config)
        print(complete, flush=True)
    except BaseException:
        run = args.output / f"{args.arm}_{args.seed}"
        save_json(run / "failure.json", {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()

