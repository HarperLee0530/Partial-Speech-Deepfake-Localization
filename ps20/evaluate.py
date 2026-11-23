"""Fixed-threshold EVAL and E3 scale-weight extraction."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import configured_seed, read_json, resolve_device, save_json, sha256
from .model import PS20Model
from .train import _dataset

from cnn_ps.diagnose_events import diagnose_events
from cnn_ps.finetune import fine_collate
from cnn_ps.metrics20 import _intervals, decision_mask
from cnn_ps.metrics160 import match_events
from cnn_ps.report_native20 import evaluate_report


EDGES_MS = (40, 80, 160, 320, 640, 1000)
EDGE_NAMES = (
    "0_40ms",
    "40_80ms",
    "80_160ms",
    "160_320ms",
    "320_640ms",
    "640_1000ms",
    "gt_1000ms",
)


def _bin(duration):
    for index, edge in enumerate(EDGES_MS):
        if duration <= edge / 1000 + 1e-12:
            return index
    return len(EDGES_MS)


def detailed_events(rows, threshold):
    truth_counts = np.zeros(7, dtype=np.int64)
    matched_counts = np.zeros(7, dtype=np.int64)
    unmatched_fp = matched = predicted = truth_total = 0
    for row in rows:
        labels = np.asarray(row["labels20"], dtype=bool)
        scores = np.asarray(row["scores20"], dtype=np.float64)
        duration = float(row["duration"])
        predicted_mask = decision_mask(scores, threshold)
        predicted_events = _intervals(predicted_mask, duration)
        truth_events = _intervals(labels, duration)
        matches, _ = match_events(predicted_events, truth_events, threshold=0.5)
        bins = np.asarray(
            [_bin(end - start) for start, end in truth_events], dtype=np.int64
        )
        truth_counts += np.bincount(bins, minlength=7)
        matched_counts += np.bincount(
            [bins[index] for _, index, _ in matches], minlength=7
        )
        matched += len(matches)
        predicted += len(predicted_events)
        truth_total += len(truth_events)
        unmatched_fp += len(predicted_events) - len(matches)
    return {
        "event_bins": {
            name: {
                "truth": int(truth_counts[index]),
                "matched": int(matched_counts[index]),
                "recall_percent": (
                    100 * matched_counts[index] / truth_counts[index]
                    if truth_counts[index]
                    else None
                ),
            }
            for index, name in enumerate(EDGE_NAMES)
        },
        "overall": {
            "matched": matched,
            "predicted": predicted,
            "truth": truth_total,
            "unmatched_fp_events": unmatched_fp,
            "event_f1_iou05_percent": (
                100 * 2 * matched / (predicted + truth_total)
                if predicted + truth_total
                else None
            ),
        },
        "boundary_localization_error": {
            "available": False,
            "reason": "The frozen native20 evaluation protocol does not define a boundary MAE.",
        },
    }


@torch.inference_mode()
def evaluate_one(name, record, data, device, collect_weights):
    model = PS20Model(record["arm"], record["seed"])
    payload = torch.load(record["best_path"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    rows, score_blocks, weight_blocks = [], [], []
    uids, lengths, durations = [], [], []
    for batch in DataLoader(data, batch_size=1, shuffle=False, collate_fn=fine_collate):
        final, outputs, alpha, layer_alpha = model(batch, collect_weights=True)
        uid = batch["uids"][0]
        count = int(batch["lengths20"][0])
        score = final[0, :count].float().cpu().numpy().copy()
        widths = batch["fine_weights"][0, :count]
        valid = (widths > 0).cpu().numpy()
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
        if collect_weights and alpha is not None:
            weight_blocks.append(
                alpha[0, :count].float().cpu().numpy()[valid].copy()
            )
    report = evaluate_report(rows, threshold=float(record["threshold"]))
    detailed = detailed_events(rows, float(record["threshold"]))
    report.update(detailed)
    report["event_error_diagnosis"] = diagnose_events(
        rows, float(record["threshold"])
    )["counts"]
    return report, rows, score_blocks, weight_blocks, {
        "uids": uids,
        "lengths": lengths,
        "durations": durations,
    }, model


def evaluate(args):
    frozen = read_json(args.frozen)
    config = read_json(args.config)
    if frozen.get("eval_read") is not False:
        raise ValueError("Frozen plan is not in the pre-EVAL state")
    expected = {
        f"{arm}_{seed}"
        for arm in config["training"]["arms"]
        for seed in config["training"]["seeds"]
    }
    if set(frozen["records"]) != expected:
        raise ValueError("Frozen plan does not match the configured experiments")
    configured_seed(config["training"]["seeds"][0], args.threads)
    data = _dataset(args.cache, "eval", config["training"]["seeds"][0])
    if data.split != "eval" or data.channels != 1:
        raise ValueError("Expected one clean EVAL cache view")
    results = {}
    for name, record in sorted(frozen["records"].items()):
        folder = args.output / name
        if (folder / "eval_metrics.json").exists():
            raise FileExistsError(f"EVAL report already exists: {name}")
        configured_seed(record["seed"], args.threads)
        report, rows, scores, weights, metadata, model = evaluate_one(
            name, record, data, args.device, collect_weights=(record["arm"] == "E3")
        )
        folder.mkdir(parents=True, exist_ok=True)
        per_recording = report.pop("per_recording")
        save_json(folder / "eval_per_recording.json", per_recording)
        save_json(folder / "eval_metrics.json", report)
        np.savez_compressed(
            folder / "eval_scores20.npz",
            uids=np.asarray(metadata["uids"]),
            lengths=np.asarray(metadata["lengths"], dtype=np.int64),
            durations=np.asarray(metadata["durations"], dtype=np.float64),
            scores20=np.concatenate(scores),
        )
        if record["arm"] == "E3":
            np.savez_compressed(
                folder / "scale_weights.npz",
                alpha40_80_160=np.concatenate(weights),
                offsets=np.r_[0, np.cumsum([len(block) for block in weights])],
                uids=np.asarray(metadata["uids"]),
                scales_ms=np.asarray([40, 80, 160], dtype=np.int64),
            )
        if record["arm"] == "E2":
            global_weights = model.multiscale.global_logits.softmax(0).detach().cpu()
            save_json(
                folder / "global_scale_weights.json",
                dict(scales_ms=[40, 80, 160], weights=global_weights.tolist()),
            )
        results[name] = report
        print(
            {
                "run": name,
                "event_f1": report["event_f1_iou05_percent"],
                "short_0_40_recall": report["event_bins"]["0_40ms"]["recall_percent"],
                "real_fpr": report["real_duration_fpr_percent"],
            },
            flush=True,
        )
    save_json(args.output / "eval_summary.json", results)
    save_json(
        args.output / "eval_open.json",
        {
            "schema": "ps20_eval_open_record_v1",
            "frozen_plan_sha256": sha256(args.frozen),
            "eval_summary_sha256": sha256(args.output / "eval_summary.json"),
            "evaluation_started_after_freeze": True,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    args.config, args.cache, args.frozen, args.output = map(
        Path, (args.config.resolve(), args.cache.resolve(), args.frozen.resolve(), args.output.resolve())
    )
    evaluate(args)


if __name__ == "__main__":
    main()

