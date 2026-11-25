"""Freeze and evaluate the pure 20ms-only baselines."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .baseline_model import PureBaselineModel, parameter_breakdown
from .baseline_train import dataset
from .common import configured_seed, read_json, resolve_device, save_json, sha256
from .evaluate import detailed_events
from .losses import training_loss_20_only

from cnn_ps.diagnose_events import diagnose_events
from cnn_ps.finetune import fine_collate
from cnn_ps.report_native20 import evaluate_report


def freeze(args, config):
    records = {}
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    for method in config["training"]["methods"]:
        for seed in seeds:
            name = f"{method}_{seed}"
            folder = args.output / name
            complete = read_json(folder / "complete.json")
            protocol = read_json(folder / "protocol.json")
            checkpoint = folder / "best.pt"
            if (
                complete["status"] != "complete"
                or complete["method"] != method
                or complete["seed"] != seed
                or complete["eval_read"] is not False
                or sha256(checkpoint) != complete["checkpoint_sha256"]
                or sha256(folder / "protocol.json") != complete["protocol_sha256"]
                or protocol["loss_coefficients"] != {"main20": 1.0, "boundary": 0.1, "consistency": 0.05}
            ):
                raise ValueError(f"Invalid baseline artifact: {name}")
            records[name] = {
                "method": method,
                "seed": seed,
                "best_path": str(checkpoint.resolve()),
                "checkpoint_sha256": sha256(checkpoint),
                "epoch": complete["epoch"],
                "threshold": complete["threshold"],
                "dev_event_f1_iou05_percent": complete["event_f1_iou05_percent"],
                "dev_real_fpr_percent": complete["real_fpr_percent"],
                "parameter_breakdown": complete["parameter_breakdown"],
                "total_seconds": complete["total_seconds"],
                "training_peak_reserved_mib": complete["gpu_peak_reserved_mib"],
            }
    plan = {
        "schema": "ps20_pure_baseline_frozen_dev_v1",
        "records": records,
        "eval_read": False,
        "calibration": "DEV only; thresholds frozen before EVAL",
    }
    save_json(args.output / "frozen_dev.json", plan)
    return plan


@torch.inference_mode()
def run_split(args, record, data, config, config_data, split):
    configured_seed(record["seed"], args.threads)
    model = PureBaselineModel(record["method"], record["seed"])
    payload = torch.load(record["best_path"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(args.device).eval()
    rows, losses, scores = [], [], []
    uids, lengths, durations = [], [], []
    for batch in DataLoader(data, batch_size=1, collate_fn=fine_collate):
        final, outputs, global_weights = model(batch, collect_global_weights=True)
        loss, _ = training_loss_20_only(final, outputs, batch, args.device)
        losses.append(float(loss))
        uid = batch["uids"][0]
        count = int(batch["lengths20"][0])
        value = final[0, :count].float().cpu().numpy().copy()
        rows.append({"uid": uid, "labels20": data.fine[uid], "scores20": value,
                     "duration": float(batch["durations"][0])})
        scores.append(value)
        uids.append(uid); lengths.append(count); durations.append(float(batch["durations"][0]))
    benchmark = [fine_collate([data.get_record(i, 0)]) for i in range(min(24, len(data)))]
    for batch in benchmark[:4]: model(batch)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    timings = []
    for batch in benchmark:
        start = time.perf_counter(); model(batch)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
    report = evaluate_report(rows, record["threshold"])
    report.update(detailed_events(rows, record["threshold"]))
    report["event_error_diagnosis"] = diagnose_events(rows, record["threshold"])["counts"]
    report["dev_loss" if split == "dev" else "test_loss"] = float(np.mean(losses))
    report["median_inference_ms"] = float(np.median(timings))
    report["parameter_breakdown"] = parameter_breakdown(model)
    report["training_seconds"] = record["total_seconds"]
    report["training_peak_reserved_mib"] = record["training_peak_reserved_mib"]
    folder = args.output / f"{record['method']}_{record['seed']}"
    per_recording = report.pop("per_recording")
    prefix = "dev_final" if split == "dev" else "test"
    save_json(folder / f"{prefix}_per_recording.json", per_recording)
    save_json(folder / f"{prefix}_metrics.json", report)
    np.savez_compressed(
        folder / f"{prefix}_scores20.npz",
        scores20=np.concatenate(scores), uids=np.asarray(uids),
        lengths=np.asarray(lengths), durations=np.asarray(durations),
    )
    if global_weights is not None:
        save_json(
            folder / f"{prefix}_global_layer_weights.json",
            {"layers": [6, 9, 12], "weights": global_weights.float().cpu().tolist()},
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-dev", required=True, type=Path)
    parser.add_argument("--data-eval", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    args.config, args.data_dev, args.data_eval, args.cache, args.output = map(
        Path, (args.config.resolve(), args.data_dev.resolve(), args.data_eval.resolve(),
               args.cache.resolve(), args.output.resolve())
    )
    config = read_json(args.config)
    frozen = freeze(args, config)
    results = {"dev": {}, "test": {}}
    for split, data_root in (("dev", args.data_dev), ("test", args.data_eval)):
        for name, record in sorted(frozen["records"].items()):
            split_key = "dev" if split == "dev" else "eval"
            data = dataset(args.cache, split_key, record["seed"], record["method"])
            audit = read_json(data_root / "sample_audit.json")
            expected_uids = audit["uids"] if split_key == "eval" else audit["dev"]["uids"]
            if data.uids != expected_uids:
                raise ValueError(f"{split}: UID order mismatch")
            results[split][name] = run_split(args, record, data, config, data_root, split)
            print({"split": split, "run": name, "event_f1": results[split][name]["event_f1_iou05_percent"]}, flush=True)
    save_json(args.output / "dev_summary.json", results["dev"])
    save_json(args.output / "test_summary.json", results["test"])
    save_json(args.output / "test_open.json", {
        "schema": "ps20_pure_baseline_test_open_v1",
        "frozen_dev_plan_sha256": sha256(args.output / "frozen_dev.json"),
        "eval_data_audit_sha256": sha256(args.data_eval / "audit.json"),
        "threshold_recalibration": False,
        "model_selection_after_eval": False,
    })


if __name__ == "__main__":
    main()

