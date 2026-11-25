"""Frozen A/B EVAL inference with no checkpoint or threshold selection."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import read_json, resolve_device, save_json, sha256
from .pilot_evaluate import evaluate_run
from .pilot_train import dataset


def validate_eval_cache(data, audit):
    reference = read_json(data.folder / "complete.json")
    ssl = data.ssl_metadata
    if len(data) != audit["recordings"]:
        raise ValueError("EVAL cache recording count differs from audit")
    if reference["labels20_sha256"] != audit["labels20_sha256"]:
        raise ValueError("EVAL 20ms label hash differs from audit")
    if audit["labels160_derived_sha256"] not in reference["labels160_source_sha256"].values():
        raise ValueError("EVAL 160ms labels were not derived from the pinned 20ms source")
    if data.uids != audit["uids"]:
        raise ValueError("EVAL cache UID order differs from audit")
    if ssl["reference_sha256"] != sha256(data.folder / "complete.json"):
        raise ValueError("EVAL WavLM cache does not belong to reference cache")
    if ssl["test_read"] is not True:
        raise ValueError("Expected an explicitly marked EVAL feature cache")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    args.config, args.data, args.cache, args.output = map(
        Path, (args.config.resolve(), args.data.resolve(), args.cache.resolve(), args.output.resolve())
    )
    config = read_json(args.config)
    frozen_path = args.output / "frozen_dev.json"
    frozen = read_json(frozen_path)
    expected = {
        f"{method}_{seed}"
        for method in config["training"]["methods"]
        for seed in config["training"]["seeds"]
    }
    if set(frozen["records"]) != expected or frozen.get("eval_read") is not False:
        raise ValueError("Invalid pre-EVAL frozen DEV plan")
    audit = read_json(args.data / "sample_audit.json")
    if audit.get("opened_after_frozen_dev") is not True:
        raise ValueError("EVAL data was not built after DEV freeze")
    data = dataset(args.cache, "eval", int(config["training"]["seeds"][0]))
    validate_eval_cache(data, audit)
    results = {}
    for name, record in sorted(frozen["records"].items()):
        folder = args.output / name
        if (folder / "test_metrics.json").exists():
            results[name] = read_json(folder / "test_metrics.json")
            continue
        report, scores, auxiliary, allowed, metadata = evaluate_run(
            name, record, data, config, args.device, args.threads
        )
        per_recording = report.pop("per_recording")
        save_json(folder / "test_per_recording.json", per_recording)
        save_json(folder / "test_metrics.json", report)
        np.savez_compressed(
            folder / "test_scores20.npz",
            scores20=np.concatenate(scores),
            uids=np.asarray(metadata["uids"]),
            lengths=np.asarray(metadata["lengths"], dtype=np.int64),
            durations=np.asarray(metadata["durations"], dtype=np.float64),
        )
        if record["method"] == "A":
            np.savez_compressed(
                folder / "test_dynamic_weights.npz",
                alpha40_80_160=np.concatenate(auxiliary),
                offsets=np.r_[0, np.cumsum([len(block) for block in auxiliary])],
                uids=np.asarray(metadata["uids"]),
                scales_ms=np.asarray([40, 80, 160], dtype=np.int64),
            )
        else:
            config_b = config["methods"][record["method"]]
            np.savez_compressed(
                folder / "test_attention_weights.npz",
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
                "test_event_f1": report["event_f1_iou05_percent"],
                "test_0_40_recall": report["event_bins"]["0_40ms"]["recall_percent"],
                "test_real_fpr": report["real_duration_fpr_percent"],
            },
            flush=True,
        )
    save_json(args.output / "test_summary.json", results)
    save_json(
        args.output / "test_open.json",
        {
            "schema": "ps20_test_open_v1",
            "frozen_dev_plan_sha256": sha256(frozen_path),
            "eval_data_audit_sha256": sha256(args.data / "audit.json"),
            "test_summary_sha256": sha256(args.output / "test_summary.json"),
            "threshold_recalibration": False,
            "model_selection_after_eval": False,
        },
    )


if __name__ == "__main__":
    main()

