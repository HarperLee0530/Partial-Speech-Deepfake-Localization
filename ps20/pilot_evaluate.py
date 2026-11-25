"""Freeze A/B DEV selections and produce final DEV-only pilot reports."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import configured_seed, read_json, resolve_device, save_json, sha256
from .evaluate import detailed_events
from .losses import training_loss
from .pilot_model import PilotModel, parameter_breakdown
from .pilot_train import dataset

from cnn_ps.diagnose_events import diagnose_events
from cnn_ps.finetune import fine_collate
from cnn_ps.report_native20 import evaluate_report


def freeze(args, config):
    methods = tuple(config["training"]["methods"])
    seeds = tuple(int(seed) for seed in config["training"]["seeds"])
    records = {}
    train_hash = set()
    dev_hash = set()
    for method in methods:
        for seed in seeds:
            name = f"{method}_{seed}"
            folder = args.output / name
            complete_path = folder / "complete.json"
            protocol_path = folder / "protocol.json"
            best_path = folder / "best.pt"
            if not all(path.is_file() for path in (complete_path, protocol_path, best_path)):
                raise FileNotFoundError(f"Incomplete pilot run: {name}")
            complete = read_json(complete_path)
            protocol = read_json(protocol_path)
            if (
                complete["status"] != "complete"
                or complete["method"] != method
                or complete["seed"] != seed
                or complete["eval_read"] is not False
                or sha256(best_path) != complete["checkpoint_sha256"]
                or sha256(protocol_path) != complete["protocol_sha256"]
                or complete["real_fpr_percent"] > 5 + 1e-10
                or protocol["losses"] != config["losses"]
            ):
                raise ValueError(f"Invalid pilot artifact: {name}")
            train_hash.add(protocol["train_uid_sha256"])
            dev_hash.add(protocol["dev_uid_sha256"])
            records[name] = {
                "method": method,
                "seed": seed,
                "best_path": str(best_path.resolve()),
                "checkpoint_sha256": sha256(best_path),
                "epoch": complete["epoch"],
                "threshold": complete["threshold"],
                "dev_event_f1_iou05_percent": complete["event_f1_iou05_percent"],
                "dev_real_fpr_percent": complete["real_fpr_percent"],
                "parameter_breakdown": complete["parameter_breakdown"],
                "total_seconds": complete["total_seconds"],
                "training_peak_reserved_mib": complete["gpu_peak_reserved_mib"],
            }
    if len(train_hash) != 1 or len(dev_hash) != 1:
        raise ValueError("A/B runs do not share exactly one sampled UID set")
    plan = {
        "schema": "ps20_pilot_frozen_dev_v1",
        "records": records,
        "train_uid_sha256": next(iter(train_hash)),
        "dev_uid_sha256": next(iter(dev_hash)),
        "eval_read": False,
        "calibration": "DEV only; no EVAL cache or label was read",
    }
    save_json(args.output / "frozen_dev.json", plan)
    return plan


@torch.inference_mode()
def evaluate_run(name, record, data, config, device, threads):
    configured_seed(record["seed"], threads)
    model = PilotModel(
        record["method"],
        record["seed"],
        width=int(config["methods"][record["method"]]["width"]),
        heads=int(config["methods"].get(record["method"], {}).get("heads", 4)),
        radius=int(config["methods"].get(record["method"], {}).get("local_radius_tokens", 2)),
    )
    payload = torch.load(record["best_path"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    rows, losses, score_blocks = [], [], []
    auxiliary_blocks, allowed_blocks = [], []
    uids, lengths, durations = [], [], []
    for batch in DataLoader(data, batch_size=1, shuffle=False, collate_fn=fine_collate):
        final, outputs, auxiliary, layer_weights = model(batch, collect_weights=True)
        loss, _ = training_loss(
            final, outputs, batch, device, config["losses"]
        )
        losses.append(float(loss))
        uid = batch["uids"][0]
        count = int(batch["lengths20"][0])
        valid_count = int((batch["fine_weights"][0, :count] > 0).sum())
        score = final[0, :count].float().cpu().numpy().copy()
        rows.append(
            {
                "uid": uid,
                "labels20": data.fine[uid],
                "scores20": score,
                "duration": float(batch["durations"][0]),
            }
        )
        score_blocks.append(score)
        uids.append(uid)
        lengths.append(count)
        durations.append(float(batch["durations"][0]))
        if record["method"] == "A":
            auxiliary_blocks.append(
                auxiliary[0, :valid_count].float().cpu().numpy().copy()
            )
        else:
            auxiliary_blocks.append(
                auxiliary[0, :, :, :valid_count].float().cpu().numpy().copy()
            )
            allowed_blocks.append(
                model.multi.last_allowed[0, :, :valid_count].cpu().numpy().copy()
            )

    benchmark_batches = [
        fine_collate([data.get_record(index, 0)])
        for index in range(min(24, len(data)))
    ]
    for batch in benchmark_batches[:4]:
        model(batch)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    timings = []
    for batch in benchmark_batches:
        start = time.perf_counter()
        model(batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)

    report = evaluate_report(rows, record["threshold"])
    detailed = detailed_events(rows, record["threshold"])
    report.update(detailed)
    report["event_error_diagnosis"] = diagnose_events(rows, record["threshold"])["counts"]
    report["dev_loss"] = float(np.mean(losses))
    report["median_inference_ms"] = float(np.median(timings))
    report["parameter_breakdown"] = parameter_breakdown(model)
    report["inference_device"] = device
    report["training_seconds"] = record["total_seconds"]
    report["training_peak_reserved_mib"] = record["training_peak_reserved_mib"]
    return report, score_blocks, auxiliary_blocks, allowed_blocks, {
        "uids": uids,
        "lengths": lengths,
        "durations": durations,
    }


def evaluate(args, config):
    frozen = freeze(args, config)
    sample = read_json(args.data / "sample_audit.json")
    data = dataset(args.cache, "dev", int(config["training"]["seeds"][0]))
    if set(data.uids) != set(sample["dev"]["uids"]):
        raise ValueError("DEV cache differs from the sampling manifest")
    results = {}
    for name, record in sorted(frozen["records"].items()):
        folder = args.output / name
        auxiliary_file = (
            folder / "dynamic_weights.npz"
            if record["method"] == "A"
            else folder / "attention_weights.npz"
        )
        if (
            not args.force_analysis
            and (folder / "dev_final_metrics.json").exists()
            and auxiliary_file.exists()
        ):
            results[name] = read_json(folder / "dev_final_metrics.json")
            continue
        report, scores, auxiliary, allowed, metadata = evaluate_run(
            name, record, data, config, args.device, args.threads
        )
        per_recording = report.pop("per_recording")
        save_json(folder / "dev_final_per_recording.json", per_recording)
        save_json(folder / "dev_final_metrics.json", report)
        np.savez_compressed(
            folder / "dev_scores20.npz",
            scores20=np.concatenate(scores),
            uids=np.asarray(metadata["uids"]),
            lengths=np.asarray(metadata["lengths"], dtype=np.int64),
            durations=np.asarray(metadata["durations"], dtype=np.float64),
        )
        if record["method"] == "A":
            np.savez_compressed(
                folder / "dynamic_weights.npz",
                alpha40_80_160=np.concatenate(auxiliary),
                offsets=np.r_[0, np.cumsum([len(block) for block in auxiliary])],
                uids=np.asarray(metadata["uids"]),
                scales_ms=np.asarray([40, 80, 160], dtype=np.int64),
            )
        else:
            config_b = config["methods"][record["method"]]
            np.savez_compressed(
                folder / "attention_weights.npz",
                att_40=np.concatenate([block[0].transpose(1, 0, 2) for block in auxiliary], axis=0),
                att_80=np.concatenate([block[1].transpose(1, 0, 2) for block in auxiliary], axis=0),
                att_160=np.concatenate([block[2].transpose(1, 0, 2) for block in auxiliary], axis=0),
                allowed_40=np.concatenate([block[0] for block in allowed], axis=0),
                allowed_80=np.concatenate([block[1] for block in allowed], axis=0),
                allowed_160=np.concatenate([block[2] for block in allowed], axis=0),
                offsets=np.r_[0, np.cumsum([block.shape[2] for block in auxiliary])],
                uids=np.asarray(metadata["uids"]),
                heads=int(config_b["heads"]),
                local_radius_tokens=int(config_b["local_radius_tokens"]),
                scales_ms=np.asarray([40, 80, 160], dtype=np.int64),
            )
        results[name] = report
        print(
            {
                "run": name,
                "event_f1": report["event_f1_iou05_percent"],
                "short_0_40": report["event_bins"]["0_40ms"]["recall_percent"],
                "fpr": report["real_duration_fpr_percent"],
            },
            flush=True,
        )
    save_json(args.output / "dev_summary.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force-analysis", action="store_true")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    args.config, args.data, args.cache, args.output = map(
        Path, (args.config.resolve(), args.data.resolve(), args.cache.resolve(), args.output.resolve())
    )
    evaluate(args, read_json(args.config))


if __name__ == "__main__":
    main()

