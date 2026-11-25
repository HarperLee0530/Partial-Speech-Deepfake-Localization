"""Frozen PS-to-LPS evaluation for B1 and B1+REBR without LPS tuning."""
from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from .common import configured_seed, manifest_hash, read_json, resolve_device, save_json, sha256
from .pilot_evaluate import evaluate_run
from .pilot_model import PilotModel
from .pilot_train import dataset
from .rebr import (
    REBRNet,
    apply_errors_to_candidates,
    attach_matches,
    candidate_list,
    evaluate_output,
    extract_detector_features,
    mask_from_candidates,
    predict_errors,
    prepare_patches,
)

from cnn_ps.metrics20 import decision_mask


def _mask_stats(records, groups):
    values = evaluate_output(records, groups)
    frame_tp = frame_fp = frame_fn = 0
    genuine_recordings = genuine_alarms = 0
    for record in records:
        labels = np.asarray(record["labels20"], dtype=bool)
        proposals = groups[record["uid"]]
        intervals = [(p.get("corrected_start", p["start"]), p.get("corrected_end", p["end"]))
                     for p in proposals]
        prediction = mask_from_candidates(intervals, len(labels), record["duration"])
        frame_tp += int((prediction & labels).sum())
        frame_fp += int((prediction & ~labels).sum())
        frame_fn += int((~prediction & labels).sum())
        if not labels.any() and record["duration"] > 0:
            genuine_recordings += 1
            genuine_alarms += int(prediction.any())
    frame_denominator = 2 * frame_tp + frame_fp + frame_fn
    values["frame_f1"] = 100 * 2 * frame_tp / frame_denominator if frame_denominator else None
    values["fully_genuine_recordings"] = genuine_recordings
    values["fully_genuine_false_alarms"] = genuine_alarms
    values["fully_genuine_false_alarm_rate"] = (
        100 * genuine_alarms / genuine_recordings if genuine_recordings else None
    )
    return values


def _compact(values):
    return {key: value for key, value in values.items() if key != "per_recording"}


def _load_b1(config, seed, frozen_record, device):
    model = PilotModel(
        "B1",
        seed,
        width=int(config["methods"]["B1"]["width"]),
        heads=int(config["methods"]["B1"]["heads"]),
        radius=int(config["methods"]["B1"]["local_radius_tokens"]),
    )
    checkpoint = Path(frozen_record["best_path"])
    if sha256(checkpoint) != frozen_record["checkpoint_sha256"]:
        raise ValueError("B1 checkpoint hash differs from frozen DEV plan")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


def evaluate_seed(args, config, seed, frozen, data, output):
    configured_seed(seed, args.threads)
    if len(data) != args.sample["recordings"]:
        raise ValueError("LPS cache recording count differs from audit")
    if manifest_hash(data.uids) != args.sample["uid_order_sha256"]:
        raise ValueError("LPS cache UID order differs from audit")
    if data.metadata["labels20_sha256"] != args.sample["labels20_sha256"]:
        raise ValueError("LPS cache labels differ from audit")
    if data.ssl_metadata.get("test_read") is not True:
        raise ValueError("LPS WavLM cache is not explicitly marked as test-only")
    name = f"B1_{seed}"
    frozen_record = frozen["records"][name]
    threshold = float(frozen_record["threshold"])
    detector, checkpoint = _load_b1(config, seed, frozen_record, args.device)

    base, scores, auxiliary, allowed, metadata = evaluate_run(
        name, frozen_record, data, config, args.device, args.threads
    )
    base_per_recording = base.pop("per_recording")
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "b1_metrics.json", base)
    save_json(output / "b1_per_recording.json", base_per_recording)
    np.savez_compressed(
        output / "b1_scores20.npz",
        scores20=np.concatenate(scores),
        uids=np.asarray(metadata["uids"]),
        lengths=np.asarray(metadata["lengths"], dtype=np.int64),
        durations=np.asarray(metadata["durations"], dtype=np.float64),
    )

    rebr_folder = args.rebr_root / name
    rebr_frozen = read_json(rebr_folder / "rebr_frozen_dev.json")
    if rebr_frozen["detector"] != "B1" or int(rebr_frozen["seed"]) != seed:
        raise ValueError("REBR frozen plan does not match B1 detector")
    if not math.isclose(float(rebr_frozen["threshold"]), threshold, rel_tol=0, abs_tol=1e-12):
        raise ValueError("REBR threshold differs from frozen B1 threshold")
    rebr_checkpoint = rebr_folder / "rebr_best.pt"
    if sha256(rebr_checkpoint) != rebr_frozen["rebr_checkpoint_sha256"]:
        raise ValueError("REBR checkpoint changed")
    rebr_payload = torch.load(rebr_checkpoint, map_location="cpu", weights_only=False)
    rebr = REBRNet().to(args.device)
    rebr.load_state_dict(rebr_payload["state_dict"], strict=True)
    rebr.eval()

    records = extract_detector_features(
        detector,
        data,
        data.uids,
        threshold,
        output / "detector_features.npz",
    )
    predictions = [row["scores20"] for row in records]
    candidates = candidate_list(records, predictions, threshold)
    match_groups = attach_matches(records, candidates)
    proposals, tensors = prepare_patches(records, match_groups, threshold)
    errors = predict_errors(rebr, tensors, args.device)
    r0, _, _ = apply_errors_to_candidates(
        proposals, np.zeros((len(proposals), 2), dtype=np.float32)
    )
    r1, _, _ = apply_errors_to_candidates(
        proposals,
        np.tile(
            np.asarray(
                [
                    rebr_frozen["r1_offsets_frames"]["start"],
                    rebr_frozen["r1_offsets_frames"]["end"],
                ],
                dtype=np.float32,
            ),
            (len(proposals), 1),
        ),
    )
    r2, details, fallback = apply_errors_to_candidates(proposals, errors)
    for record in records:
        r0.setdefault(record["uid"], [])
        r1.setdefault(record["uid"], [])
        r2.setdefault(record["uid"], [])
    for record in records:
        original = decision_mask(record["scores20"], threshold)
        rebuilt = mask_from_candidates(
            [(p["start"], p["end"]) for p in r0[record["uid"]]],
            len(record["labels20"]),
            record["duration"],
        )
        if not np.array_equal(original, rebuilt[:len(original)]):
            raise AssertionError(f"{record['uid']}: R0 does not reproduce B1 mask")

    reports = {}
    for mode, groups in (("R0", r0), ("R1", r1), ("R2", r2)):
        full = _mask_stats(records, groups)
        candidate_only = evaluate_output(records, groups, candidate_only=True)
        reports[mode] = {
            "main_mask": _compact(full),
            "candidates_only": _compact(candidate_only),
        }
    if not math.isclose(
        reports["R0"]["main_mask"]["main_mask_event_f1_iou05"],
        base["event_f1_iou05_percent"],
        rel_tol=0,
        abs_tol=1e-8,
    ):
        raise AssertionError("B1 R0 event F1 differs from native report")
    if not math.isclose(
        reports["R0"]["main_mask"]["real_duration_fpr"],
        base["real_duration_fpr_percent"],
        rel_tol=0,
        abs_tol=1e-8,
    ):
        raise AssertionError("B1 R0 FPR differs from native report")
    save_json(
        output / "rebr_metrics.json",
        {
            "detector": "B1",
            "seed": seed,
            "threshold": threshold,
            "detector_checkpoint_sha256": sha256(checkpoint),
            "rebr_checkpoint_sha256": sha256(rebr_checkpoint),
            "training_source": "non-OOF PS train predictions",
            "candidate_count": len(proposals),
            "fallback_count": fallback,
            "methods": reports,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--lps-data", type=Path, required=True)
    parser.add_argument("--rebr-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    config = read_json(args.config)
    args.sample = read_json(args.lps_data / "sample_audit.json")
    frozen = read_json(Path("results/csrpb_full_20261125/frozen_dev.json"))
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in (666, 667, 668):
        data = dataset(args.cache, "eval", seed)
        evaluate_seed(args, config, seed, frozen, data, args.output / f"B1_{seed}")


if __name__ == "__main__":
    main()
