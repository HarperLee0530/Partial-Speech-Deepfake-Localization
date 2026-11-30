"""Evaluate frozen W0, B1 and B1+REBR on the fixed robustness subset."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .baseline_model import PureBaselineModel, parameter_breakdown as baseline_parameters
from .baseline_train import dataset as baseline_dataset
from .common import configured_seed, read_json, resolve_device, save_json, sha256
from .evaluate import detailed_events
from .pilot_model import PilotModel, parameter_breakdown as pilot_parameters
from .pilot_train import dataset as pilot_dataset
from .rebr import (
    REBRNet,
    apply_errors_to_candidates,
    candidate_list,
    evaluate_output,
    extract_detector_features,
    mask_from_candidates,
    predict_errors,
    prepare_patches,
)

from cnn_ps.diagnose_events import diagnose_events
from cnn_ps.finetune import fine_collate
from cnn_ps.metrics20 import decision_mask
from cnn_ps.report_native20 import evaluate_report


CONDITIONS = ("clean", "noise20", "noise10", "mp3_128", "mp3_64")


def _load_w0(checkpoint):
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("method") != "W0" or int(payload.get("seed", -1)) != 666:
        raise ValueError("Expected frozen W0 seed 666 checkpoint")
    model = PureBaselineModel("W0", 666)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model, float(payload["threshold"]), sha256(checkpoint)


def _load_b1(checkpoint, config, device):
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("method") != "B1" or int(payload.get("seed", -1)) != 666:
        raise ValueError("Expected frozen B1 seed 666 checkpoint")
    options = config["methods"]["B1"]
    model = PilotModel(
        "B1",
        666,
        width=int(options["width"]),
        heads=int(options["heads"]),
        radius=int(options["local_radius_tokens"]),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval(), float(payload["threshold"]), sha256(checkpoint)


def _load_rebr(folder, threshold, device):
    folder = Path(folder)
    frozen = read_json(folder / "rebr_frozen_dev.json")
    if frozen["detector"] != "B1" or int(frozen["seed"]) != 666:
        raise ValueError("Unexpected REBR frozen plan")
    if not math.isclose(float(frozen["threshold"]), threshold, rel_tol=0, abs_tol=1e-12):
        raise ValueError("REBR threshold differs from B1 threshold")
    checkpoint = folder / "rebr_best.pt"
    if sha256(checkpoint) != frozen["rebr_checkpoint_sha256"]:
        raise ValueError("REBR checkpoint hash mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = REBRNet().to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval(), frozen, sha256(checkpoint)


def _evaluate_w0(data, model, threshold, device):
    model.to(device).eval()
    rows = []
    scores, uids, lengths, durations = [], [], [], []
    with torch.inference_mode():
        for batch in DataLoader(data, batch_size=1, shuffle=False, collate_fn=fine_collate):
            final, _ = model(batch)
            uid = batch["uids"][0]
            count = int(batch["lengths20"][0])
            value = final[0, :count].float().cpu().numpy().copy()
            rows.append(
                {
                    "uid": uid,
                    "labels20": data.fine[uid],
                    "scores20": value,
                    "duration": float(batch["durations"][0]),
                }
            )
            scores.append(value)
            uids.append(uid)
            lengths.append(count)
            durations.append(float(batch["durations"][0]))
    report = evaluate_report(rows, threshold)
    report.update(detailed_events(rows, threshold))
    report["event_error_diagnosis"] = diagnose_events(rows, threshold)["counts"]
    report["parameter_breakdown"] = baseline_parameters(model)
    return report, {
        "scores20": np.concatenate(scores),
        "uids": np.asarray(uids),
        "lengths": np.asarray(lengths, dtype=np.int64),
        "durations": np.asarray(durations, dtype=np.float64),
    }


def _evaluate_b1_and_rebr(
    data, model, threshold, rebr_model, rebr_frozen, device, temporary_features
):
    empty_groups = {uid: [] for uid in data.uids}
    records = extract_detector_features(
        model, data, data.uids, threshold, temporary_features
    )
    b1_report = evaluate_report(records, threshold)
    b1_report.update(detailed_events(records, threshold))
    b1_report["event_error_diagnosis"] = diagnose_events(records, threshold)["counts"]
    b1_report["parameter_breakdown"] = pilot_parameters(model)

    predictions = [record["scores20"] for record in records]
    candidates = candidate_list(records, predictions, threshold)
    groups = {uid: [] for uid in data.uids}
    for candidate in candidates:
        groups[candidate["uid"]].append(candidate)
    proposals, tensors = prepare_patches(records, groups, threshold)
    r0_groups, _, _ = apply_errors_to_candidates(
        proposals, np.zeros((len(proposals), 2), dtype=np.float32)
    )
    errors = predict_errors(rebr_model, tensors, device)
    r2_groups, details, fallback = apply_errors_to_candidates(proposals, errors)
    for record in records:
        r0_groups.setdefault(record["uid"], [])
        r2_groups.setdefault(record["uid"], [])
        rebuilt = mask_from_candidates(
            [(p["start"], p["end"]) for p in r0_groups[record["uid"]]],
            len(record["labels20"]),
            record["duration"],
        )
        if not np.array_equal(
            decision_mask(record["scores20"], threshold),
            rebuilt[: len(record["labels20"])],
        ):
            raise AssertionError(f"{record['uid']}: REBR R0 changed B1 mask")
    r0 = evaluate_output(records, r0_groups)
    r2 = evaluate_output(records, r2_groups)
    for ours, native in (
        ("main_mask_event_f1_iou05", b1_report["event_f1_iou05_percent"]),
        ("real_duration_fpr", b1_report["real_duration_fpr_percent"]),
    ):
        if not math.isclose(float(r0[ours]), float(native), rel_tol=0, abs_tol=1e-8):
            raise AssertionError(f"B1/REBR R0 mismatch for {ours}")
    r2["candidate_only"] = evaluate_output(records, r2_groups, candidate_only=True)
    r2["fallback_count"] = int(fallback)
    r2["r1_offsets_frames"] = rebr_frozen["r1_offsets_frames"]
    return b1_report, r2, details


def evaluate_condition(
    condition,
    data_root,
    cache_root,
    output_root,
    b1_config,
    w0_checkpoint,
    b1_checkpoint,
    rebr_folder,
    device,
    threads,
):
    configured_seed(666, threads)
    sample = read_json(data_root / "sample_audit.json")
    sample_uid_sha256 = sample.get("uid_order_sha256") or sample["eval"][
        "uid_order_sha256"
    ]
    w0_data = baseline_dataset(cache_root, "eval", 666, "W0")
    b1_data = pilot_dataset(cache_root, "eval", 666)
    if w0_data.uids != sample["uids"] or b1_data.uids != sample["uids"]:
        raise ValueError(f"{condition}: cache UID order differs from fixed sample")
    w0_model, w0_threshold, w0_sha = _load_w0(w0_checkpoint)
    b1_model, b1_threshold, b1_sha = _load_b1(
        b1_checkpoint, b1_config, device
    )
    rebr_model, rebr_frozen, rebr_sha = _load_rebr(
        rebr_folder, b1_threshold, device
    )
    folder = output_root / condition
    folder.mkdir(parents=True, exist_ok=True)

    w0_report, w0_scores = _evaluate_w0(w0_data, w0_model, w0_threshold, device)
    w0_per_recording = w0_report.pop("per_recording")
    save_json(folder / "w0_metrics.json", w0_report)
    save_json(folder / "w0_per_recording.json", w0_per_recording)
    np.savez_compressed(folder / "w0_scores20.npz", **w0_scores)

    b1_report, rebr_report, rebr_details = _evaluate_b1_and_rebr(
        b1_data,
        b1_model,
        b1_threshold,
        rebr_model,
        rebr_frozen,
        device,
        folder / "detector_features.npz",
    )
    b1_per_recording = b1_report.pop("per_recording")
    rebr_per_recording = rebr_report.pop("per_recording")
    save_json(folder / "b1_metrics.json", b1_report)
    save_json(folder / "b1_per_recording.json", b1_per_recording)
    save_json(folder / "b1_rebr_metrics.json", rebr_report)
    save_json(folder / "b1_rebr_per_recording.json", rebr_per_recording)
    save_json(folder / "b1_rebr_candidates.json", rebr_details)
    save_json(
        folder / "frozen_plan.json",
        {
            "schema": "ps20_robustness_evaluation_plan_v1",
            "condition": condition,
            "sample_uid_order_sha256": sample_uid_sha256,
            "w0": {
                "checkpoint": str(w0_checkpoint.resolve()),
                "checkpoint_sha256": w0_sha,
                "threshold": w0_threshold,
            },
            "b1": {
                "checkpoint": str(b1_checkpoint.resolve()),
                "checkpoint_sha256": b1_sha,
                "threshold": b1_threshold,
            },
            "rebr": {
                "folder": str(rebr_folder.resolve()),
                "checkpoint_sha256": rebr_sha,
                "threshold": b1_threshold,
                "training_source": "non-OOF PS train predictions",
            },
            "threshold_recalibration": False,
            "checkpoint_selection": False,
        },
    )
    summary = {
        "condition": condition,
        "recordings": len(sample["uids"]),
        "w0_event_f1_iou05": w0_report["event_f1_iou05_percent"],
        "b1_event_f1_iou05": b1_report["event_f1_iou05_percent"],
        "b1_rebr_event_f1_iou05": rebr_report["main_mask_event_f1_iou05"],
        "w0_real_duration_fpr": w0_report["real_duration_fpr_percent"],
        "b1_real_duration_fpr": b1_report["real_duration_fpr_percent"],
        "b1_rebr_real_duration_fpr": rebr_report["real_duration_fpr"],
    }
    print(summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--w0-checkpoint", type=Path, required=True)
    parser.add_argument("--b1-checkpoint", type=Path, required=True)
    parser.add_argument("--rebr-folder", type=Path, required=True)
    parser.add_argument("--b1-config", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    conditions = args.condition or list(CONDITIONS)
    b1_config = read_json(args.b1_config)
    results = {}
    for condition in conditions:
        results[condition] = evaluate_condition(
            condition,
            args.work / "data" / condition,
            args.work / "caches" / condition,
            args.output,
            b1_config,
            args.w0_checkpoint.resolve(),
            args.b1_checkpoint.resolve(),
            args.rebr_folder.resolve(),
            args.device,
            args.threads,
        )
    if len(conditions) == len(CONDITIONS):
        save_json(args.output / "test_summary.json", results)
        sample = read_json(args.output / "sample" / "sample_audit.json")
        audio = read_json(args.output / "condition_audio_audit.json")
        plans = {
            condition: read_json(args.output / condition / "frozen_plan.json")
            for condition in CONDITIONS
        }
        sample_sha = sample["selected_uid_order_sha256"]
        checks = {
            "sample_size_300": sample["sample_size"] == 300,
            "five_conditions": sorted(results) == sorted(CONDITIONS),
            "same_sample_all_conditions": all(
                plan["sample_uid_order_sha256"] == sample_sha
                for plan in plans.values()
            ),
            "single_frozen_w0_threshold": len(
                {float(plan["w0"]["threshold"]) for plan in plans.values()}
            )
            == 1,
            "single_frozen_b1_threshold": len(
                {float(plan["b1"]["threshold"]) for plan in plans.values()}
            )
            == 1,
            "rebr_uses_b1_threshold": all(
                math.isclose(
                    float(plan["rebr"]["threshold"]),
                    float(plan["b1"]["threshold"]),
                    rel_tol=0,
                    abs_tol=1e-12,
                )
                for plan in plans.values()
            ),
            "threshold_recalibration_false": all(
                plan["threshold_recalibration"] is False
                for plan in plans.values()
            ),
            "all_audio_lengths_preserved": all(
                audio[condition]["all_lengths_preserved"]
                for condition in CONDITIONS
            ),
            "all_conditions_have_300_recordings": all(
                row["recordings"] == 300 for row in results.values()
            ),
        }
        save_json(
            args.output / "AUDIT.json",
            {
                "schema": "ps20_robustness_audit_v1",
                "checks": checks,
                "passed": all(checks.values()),
                "sample_uid_order_sha256": sample_sha,
                "frozen_plans": plans,
            },
        )
        if not all(checks.values()):
            raise AssertionError(checks)
        save_json(
            args.output / "evaluation_open.json",
            {
                "schema": "ps20_robustness_evaluation_open_v1",
                "conditions": list(CONDITIONS),
                "sample_size": 300,
                "threshold_recalibration": False,
                "checkpoint_selection": False,
                "test_samples_used_for_selection": False,
            },
        )


if __name__ == "__main__":
    main()
