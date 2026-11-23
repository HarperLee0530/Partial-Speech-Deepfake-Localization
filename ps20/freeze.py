"""Freeze every trained checkpoint and DEV threshold before any EVAL read."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import read_json, save_json, sha256


ARMS = ("E0", "A0", "S1", "E2", "E3")


def freeze(output, config):
    output = output.resolve()
    seeds = tuple(config["training"]["seeds"])
    expected = {(arm, seed) for arm in ARMS for seed in seeds}
    records = {}
    shared = set()
    shared_adapter = set()
    train_uids = set()
    dev_uids = set()
    for arm, seed in sorted(expected):
        name = f"{arm}_{seed}"
        folder = output / name
        complete_path = folder / "complete.json"
        protocol_path = folder / "protocol.json"
        history_path = folder / "history.json"
        checkpoint = folder / "best.pt"
        if not all(path.is_file() for path in (complete_path, protocol_path, history_path, checkpoint)):
            raise FileNotFoundError(f"Incomplete training artifacts: {name}")
        complete = read_json(complete_path)
        protocol = read_json(protocol_path)
        if (
            complete.get("status") != "complete"
            or complete.get("arm") != arm
            or complete.get("seed") != seed
            or complete.get("trained_epochs") != config["training"]["epochs"]
            or complete.get("real_fpr_percent") > 5 + 1e-10
            or sha256(checkpoint) != complete["checkpoint_sha256"]
            or sha256(protocol_path) != complete["protocol_sha256"]
            or sha256(history_path) != complete["history_sha256"]
            or complete.get("eval_read") is not False
            or protocol.get("losses") != config["arms"][arm]["losses"]
            or protocol.get("batch_size") != config["training"]["batch_size"]
            or protocol.get("epochs") != config["training"]["epochs"]
        ):
            raise ValueError(f"Training artifact mismatch: {name}")
        payload = __import__("torch").load(checkpoint, map_location="cpu", weights_only=False)
        if (
            payload.get("schema") != "ps20_four_resolution_checkpoint_v1"
            or payload.get("arm") != arm
            or payload.get("seed") != seed
            or payload.get("epoch") != complete["epoch"]
            or payload.get("threshold") != complete["threshold"]
            or payload.get("event_f1_iou05_percent") != complete["event_f1_iou05_percent"]
        ):
            raise ValueError(f"Checkpoint provenance mismatch: {name}")
        shared.add(protocol["shared_salf_sha256"])
        shared_adapter.add(protocol["shared_adapter_fine_sha256"])
        train_uids.add(protocol["train_uid_sha256"])
        dev_uids.add(protocol["dev_uid_sha256"])
        records[name] = {
            "arm": arm,
            "seed": seed,
            "best_path": str(checkpoint.resolve()),
            "checkpoint_sha256": sha256(checkpoint),
            "complete_path": str(complete_path.resolve()),
            "complete_sha256": sha256(complete_path),
            "protocol_sha256": sha256(protocol_path),
            "history_sha256": sha256(history_path),
            "epoch": complete["epoch"],
            "threshold": complete["threshold"],
            "dev_event_f1_iou05_percent": complete["event_f1_iou05_percent"],
            "dev_real_fpr_percent": complete["real_fpr_percent"],
            "parameter_count": complete["parameter_count"],
        }
    if set(records) != {f"{arm}_{seed}" for arm, seed in expected}:
        raise AssertionError("Frozen plan does not contain exactly the configured runs")
    if len(shared) != 1 or len(shared_adapter) != 1 or len(train_uids) != 1 or len(dev_uids) != 1:
        raise ValueError("Runs do not share one base initialization or data protocol")
    plan = {
        "schema": "ps20_frozen_evaluation_plan_v1",
        "records": records,
        "arms": list(ARMS),
        "seeds": list(seeds),
        "shared_salf_sha256": next(iter(shared)),
        "shared_adapter_fine_sha256": next(iter(shared_adapter)),
        "train_uid_sha256": next(iter(train_uids)),
        "dev_uid_sha256": next(iter(dev_uids)),
        "calibration": "DEV only; all thresholds frozen before EVAL",
        "eval_read": False,
    }
    save_json(output / "frozen.json", plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    result = freeze(args.output, read_json(args.config))
    print({"frozen_runs": len(result["records"]), "eval_read": result["eval_read"]})


if __name__ == "__main__":
    main()

