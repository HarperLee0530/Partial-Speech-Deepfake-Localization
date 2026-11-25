"""Lightweight event-boundary residual regression (REBR) on frozen detectors."""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .common import configured_seed, read_json, resolve_device, save_json, sha256
from .pilot_model import PilotModel
from .pilot_train import dataset as detector_dataset

from cnn_ps.finetune import fine_collate
from cnn_ps.metrics20 import _intervals, decision_mask
from cnn_ps.metrics160 import match_events
from cnn_ps.report_native20 import evaluate_report


STEP = 0.02
EDGE_NAMES = ("0_40ms", "40_80ms", "80_160ms", "160_320ms", "320_640ms", "640_1000ms", "gt_1000ms")
EDGES = (40, 80, 160, 320, 640, 1000)


def bin_name(duration):
    ms = duration * 1000
    return EDGE_NAMES[
        next((i for i, edge in enumerate(EDGES) if ms <= edge + 1e-9), len(EDGES))
    ]


def intervals_from_mask(mask, duration):
    return _intervals(np.asarray(mask, dtype=bool), float(duration))


def frame_indices(interval, duration, labels_count):
    start = int(round(float(interval[0]) / STEP))
    end = int(math.ceil(float(interval[1]) / STEP - 1e-12))
    return max(0, start), min(int(labels_count), max(start + 1, end))


def build_patch(h, z, widths, start, end, tau, duration):
    """Build exactly 16 start + 16 end + 4 interior duration-pooled positions."""
    h = np.asarray(h, dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    widths = np.asarray(widths, dtype=np.float32)
    proposals = np.zeros((36, 256), dtype=np.float32)
    probs = np.zeros(36, dtype=np.float32)
    clipped = np.zeros(36, dtype=np.float32)
    masks = np.zeros(36, dtype=np.float32)
    relative = np.zeros(36, dtype=np.float32)
    for region, center in ((0, start - 8), (16, end - 8)):
        for j in range(16):
            index = center + j
            rel = 2.0 * j / 15.0 - 1.0
            if 0 <= index < len(z) and widths[index] > 0 and np.isfinite(z[index]):
                proposals[region + j] = h[index]
                probs[region + j] = 1.0 / (1.0 + math.exp(-float(z[index])))
                clipped[region + j] = np.clip(float(z[index]) - tau, -10.0, 10.0) / 10.0
                masks[region + j] = 1.0
                relative[region + j] = rel
    candidate_start, candidate_end = start * STEP, min(float(duration), end * STEP)
    candidate_end = max(candidate_start, candidate_end)
    bin_edges = np.linspace(candidate_start, candidate_end, 5)
    all_probability_numerator = 0.0
    all_probability_denominator = 0.0
    for k in range(4):
        left, right = bin_edges[k], bin_edges[k + 1]
        overlap_sum = 0.0
        feature_sum = np.zeros(256, dtype=np.float64)
        probability_sum = 0.0
        for index in range(max(0, start), min(len(z), end)):
            frame_start = index * STEP
            frame_end = min(float(duration), frame_start + STEP)
            overlap = max(0.0, min(frame_end, right) - max(frame_start, left))
            if overlap <= 0:
                continue
            overlap_sum += overlap
            feature_sum += h[index].astype(np.float64) * overlap
            probability_sum += float(1.0 / (1.0 + math.exp(-float(z[index])))) * overlap
            all_probability_numerator += float(1.0 / (1.0 + math.exp(-float(z[index])))) * overlap
            all_probability_denominator += overlap
        if overlap_sum > 0:
            proposals[32 + k] = (feature_sum / overlap_sum).astype(np.float32)
            probs[32 + k] = probability_sum / overlap_sum
            candidate_z = float((feature_sum / overlap_sum).sum()) * 0.0
            # The interior logit statistic is the duration-weighted candidate logit.
            candidate_z = float(np.average(z[max(0, start):min(len(z), end)],
                                           weights=widths[max(0, start):min(len(z), end)]))
            clipped[32 + k] = np.clip(candidate_z - tau, -10.0, 10.0) / 10.0
            masks[32 + k] = 1.0
            relative[32 + k] = -1.0 + 2.0 * (k + 0.5) / 4.0
    mean_probability = (
        all_probability_numerator / all_probability_denominator
        if all_probability_denominator > 0
        else 0.0
    )
    scalar = np.asarray([math.log1p((end - start)), mean_probability], dtype=np.float32)
    return proposals, probs, clipped, masks, relative, scalar


class REBRNet(nn.Module):
    def __init__(self, feature_dim=256, position_dim=16):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.position_projection = nn.Linear(feature_dim, position_dim)
        self.mlp = nn.Sequential(
            nn.Linear(36 * 20 + 2, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, raw, probability, clipped, mask, relative, scalar):
        projected = self.position_projection(self.norm(raw.float()))
        value = torch.cat(
            [
                projected,
                probability[..., None],
                clipped[..., None],
                mask[..., None],
                relative[..., None],
            ],
            dim=-1,
        )
        value = value * mask[..., None]
        return self.mlp(torch.cat([value.flatten(1), scalar], dim=-1))


def _quantize(value, duration):
    index = int(math.floor(value / STEP + 0.5 - 1e-12))
    index = max(0, index)
    quantized = min(float(duration), index * STEP)
    if abs(float(duration) - value) < abs(quantized - value):
        quantized = float(duration)
    return quantized


def apply_correction(interval, start_error, end_error, duration):
    """Apply two frame-unit errors and the mandated quantization/fallback."""
    start, end = map(float, interval)
    transformed = []
    for original, error in ((start, start_error), (end, end_error)):
        if not np.isfinite(error):
            return True, "nonfinite_output", (start, end)
        desired = float(np.clip(original - STEP * error, original - 0.08, original + 0.08))
        desired = float(np.clip(desired, 0.0, duration))
        legal = np.arange(0, int(math.floor(duration / STEP + 1e-9)) + 1) * STEP
        legal = legal[(legal >= max(0.0, original - 0.08 - 1e-12))
                      & (legal <= min(duration, original + 0.08 + 1e-12))]
        choices = list(legal)
        if duration > choices[-1] + 1e-12 and abs(duration - original) <= 0.08 + 1e-12:
            choices.append(float(duration))
        if not choices:
            return True, "no_legal_boundary", (start, end)
        quantized = min(choices, key=lambda value: (abs(value - desired), value))
        transformed.append(float(quantized))
    new_start, new_end = transformed
    if new_end <= new_start:
        return True, "empty_or_reversed", (new_start, new_end)
    return False, None, (new_start, new_end)


def mask_from_candidates(candidates, count, duration):
    mask = np.zeros(count, dtype=bool)
    for start, end in candidates:
        left = int(math.ceil(start / STEP - 1e-12))
        right = int(math.ceil(end / STEP - 1e-12))
        mask[max(0, left):min(count, right)] = True
    return mask


def _pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else 0.0


def compact_metrics(metrics):
    compact = {}
    for mode, values in metrics.items():
        compact[mode] = {
            key: value
            for key, value in values.items()
            if key not in ("per_recording", "candidates_only")
        }
        if "candidates_only" in values:
            compact[mode]["candidates_only"] = {
                key: value
                for key, value in values["candidates_only"].items()
                if key != "per_recording"
            }
    return compact


def evaluate_output(records, output_by_uid, candidate_only=False):
    tp = fp = fn = tn = 0.0
    truth_counts = np.zeros(7, dtype=np.int64)
    matched_counts = np.zeros(7, dtype=np.int64)
    unmatched = short_fp = audio_seconds = 0.0
    per_record = []
    for record in records:
        labels = np.asarray(record["labels20"], dtype=bool)
        duration = float(record["duration"])
        proposals = output_by_uid[record["uid"]]
        intervals = [(p.get("corrected_start", p["start"]), p.get("corrected_end", p["end"]))
                     for p in proposals]
        mask = mask_from_candidates(intervals, len(labels), duration)
        starts = np.arange(len(labels)) * STEP
        widths = np.maximum(0.0, np.minimum(starts + STEP, duration) - starts)
        tp += widths[mask & labels].sum(); fp += widths[mask & ~labels].sum()
        fn += widths[~mask & labels].sum(); tn += widths[~mask & ~labels].sum()
        audio_seconds += duration
        truth_events = intervals_from_mask(labels, duration)
        predicted_events = intervals if candidate_only else intervals_from_mask(mask, duration)
        matches, _ = match_events(predicted_events, truth_events, 0.5)
        bins = np.asarray(
            [EDGE_NAMES.index(bin_name(b-a)) for a, b in truth_events],
            dtype=np.int64,
        )
        truth_counts += np.bincount(bins, minlength=7)
        matched_counts += np.bincount([bins[t] for _, t, _ in matches], minlength=7)
        matched_predictions = {p for p, _, _ in matches}
        record_unmatched = len(predicted_events) - len(matches)
        unmatched += record_unmatched
        short_fp += sum(
            (b-a) <= .16 + 1e-12
            for p, (a, b) in enumerate(predicted_events)
            if p not in matched_predictions
        )
        per_record.append(dict(uid=record["uid"], predicted_events=len(predicted_events),
                               truth_events=len(truth_events), matched_events=len(matches),
                               unmatched_fp_events=record_unmatched,
                               real_duration_fpr=_pct(widths[mask & ~labels].sum(),
                                                       widths[~labels].sum())))
    counts = {}
    for threshold in (0.5, 0.75, 0.9):
        matched = pred = truth = 0
        for record in records:
            labels = np.asarray(record["labels20"], dtype=bool)
            duration = float(record["duration"])
            intervals = [(p.get("corrected_start", p["start"]), p.get("corrected_end", p["end"]))
                         for p in output_by_uid[record["uid"]]]
            if not candidate_only:
                intervals = intervals_from_mask(mask_from_candidates(intervals, len(labels), duration), duration)
            gt = intervals_from_mask(labels, duration)
            m, _ = match_events(intervals, gt, threshold)
            matched += len(m); pred += len(intervals); truth += len(gt)
        counts[threshold] = dict(matched=matched, predicted=pred, truth=truth,
                                 event_f1=_pct(2*matched, pred+truth))
    c05 = counts[0.5]
    prefix = "candidate" if candidate_only else "main_mask"
    result = {
        f"{prefix}_event_f1_iou05": counts[0.5]["event_f1"],
        f"{prefix}_event_f1_iou075": counts[0.75]["event_f1"],
        f"{prefix}_event_f1_iou09": counts[0.9]["event_f1"],
        "event_precision_iou05": _pct(c05["matched"], c05["predicted"]),
        "event_recall_iou05": _pct(c05["matched"], c05["truth"]),
        "duration_f1": _pct(2*tp, 2*tp + fp + fn),
        "duration_recall": _pct(tp, tp+fn),
        "real_duration_fpr": _pct(fp, fp+tn),
        "unmatched_fp_per_hour": 3600*unmatched/audio_seconds if audio_seconds else 0.0,
        "short_fp_per_hour": 3600*short_fp/audio_seconds if audio_seconds else 0.0,
        "event_bins": {
            name: {"truth": int(truth_counts[i]), "matched": int(matched_counts[i]),
                   "recall": _pct(int(matched_counts[i]), int(truth_counts[i]))}
            for i, name in enumerate(EDGE_NAMES)
        },
        "per_recording": per_record,
    }
    return result


def prepare_patches(records, proposals_by_uid, tau):
    proposals, patch_values = [], []
    for record in records:
        for proposal in proposals_by_uid.get(record["uid"], []):
            patch_values.append(build_patch(
                record["h"], record["scores20"], record["weights20"],
                proposal["frame_start"], proposal["frame_end"], tau, record["duration"]
            ))
            proposals.append(proposal)
    tensors = [torch.from_numpy(np.stack([p[i] for p in patch_values])) for i in range(6)]
    return proposals, tensors


def predict_errors(model, tensors, device, batch_size=256):
    if model is None:
        return np.zeros((len(tensors[0]), 2), dtype=np.float32)
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(tensors[0]), batch_size):
            batch = [value[start:start+batch_size].to(device) for value in tensors]
            outputs.append(model(*batch).float().cpu().numpy())
    return np.concatenate(outputs)


def apply_errors_to_candidates(proposals, errors):
    grouped = {}
    fallback = 0
    details = []
    for proposal, (start_error, end_error) in zip(proposals, errors):
        failed, reason, corrected = apply_correction(
            (proposal["start"], proposal["end"]), float(start_error),
            float(end_error), float(proposal["duration"])
        )
        fallback += int(failed)
        item = dict(proposal, start_error_hat=float(start_error), end_error_hat=float(end_error),
                    corrected_start=float(corrected[0]), corrected_end=float(corrected[1]),
                    correction_fallback=failed, fallback_reason=reason,
                    start_motion_ms=1000*(corrected[0]-proposal["start"]),
                    end_motion_ms=1000*(corrected[1]-proposal["end"]))
        grouped.setdefault(item["uid"], []).append(item)
        details.append(item)
    return grouped, details, fallback


def attach_matches(records, proposals):
    grouped = {}
    for record in records:
        grouped[record["uid"]] = []
    for proposal in proposals:
        grouped.setdefault(proposal["uid"], []).append(proposal)
    for record in records:
        truth = intervals_from_mask(np.asarray(record["labels20"], dtype=bool), record["duration"])
        candidates = grouped.get(record["uid"], [])
        matches, _ = match_events([(p["start"], p["end"]) for p in candidates], truth, .5)
        for p_index, t_index, iou in matches:
            candidates[p_index]["gt_index"] = t_index
            candidates[p_index]["gt_start"] = truth[t_index][0]
            candidates[p_index]["gt_end"] = truth[t_index][1]
            candidates[p_index]["original_iou"] = iou
    return grouped


def boundary_pair_summary(records, grouped):
    rows = []
    for record in records:
        truth = intervals_from_mask(np.asarray(record["labels20"], dtype=bool), record["duration"])
        for proposal in grouped[record["uid"]]:
            if "gt_index" not in proposal:
                continue
            a, b = truth[proposal["gt_index"]]
            rows.append({
                "proposal_id": proposal["proposal_id"],
                "pre_start_ms": 1000*(proposal["start"]-a),
                "pre_end_ms": 1000*(proposal["end"]-b),
                "post_start_ms": 1000*(proposal["corrected_start"]-a),
                "post_end_ms": 1000*(proposal["corrected_end"]-b),
                "start_abs_before": abs(proposal["start"]-a),
                "end_abs_before": abs(proposal["end"]-b),
                "start_abs_after": abs(proposal["corrected_start"]-a),
                "end_abs_after": abs(proposal["corrected_end"]-b),
            })
    if not rows:
        return {"pairs": 0}
    array = np.asarray([[r[k] for k in ("pre_start_ms","pre_end_ms","post_start_ms","post_end_ms",
                                       "start_abs_before","end_abs_before","start_abs_after","end_abs_after")]
                        for r in rows])
    return {
        "events": rows,
        "pairs": len(rows),
        "pre_start_mae_ms": float(array[:,4].mean()),
        "pre_end_mae_ms": float(array[:,5].mean()),
        "post_start_mae_ms": float(array[:,6].mean()),
        "post_end_mae_ms": float(array[:,7].mean()),
        "pre_start_signed_mean_ms": float(array[:,0].mean()),
        "pre_end_signed_mean_ms": float(array[:,1].mean()),
        "post_start_signed_mean_ms": float(array[:,2].mean()),
        "post_end_signed_mean_ms": float(array[:,3].mean()),
        "start_improved": int((array[:,6] < array[:,4]).sum()),
        "start_worsened": int((array[:,6] > array[:,4]).sum()),
        "start_unchanged": int((array[:,6] == array[:,4]).sum()),
        "start_exact_before": int((array[:,4] == 0).sum()),
        "end_improved": int((array[:,7] < array[:,5]).sum()),
        "end_worsened": int((array[:,7] > array[:,5]).sum()),
        "end_unchanged": int((array[:,7] == array[:,5]).sum()),
        "end_exact_before": int((array[:,5] == 0).sum()),
    }


def candidate_list(records, predictions, tau):
    proposals = []
    for record, z in zip(records, predictions):
        duration = float(record["duration"])
        events = intervals_from_mask(decision_mask(z, tau), duration)
        for index, (start, end) in enumerate(events):
            a, b = frame_indices((start, end), duration, len(record["labels20"]))
            proposals.append(dict(uid=record["uid"], proposal_id=f"{record['uid']}:{index}",
                                  start=float(start), end=float(end), frame_start=a,
                                  frame_end=b, duration=duration))
    return proposals


def matched_training_examples(records, predictions, proposals, tau):
    by_uid = {}
    for proposal in proposals:
        by_uid.setdefault(proposal["uid"], []).append(proposal)
    examples = []
    for record, z in zip(records, predictions):
        events = by_uid.get(record["uid"], [])
        truth = intervals_from_mask(np.asarray(record["labels20"], dtype=bool), float(record["duration"]))
        predicted_intervals = [(p["start"], p["end"]) for p in events]
        matches, _ = match_events(predicted_intervals, truth, 0.5)
        for p_index, t_index, iou in matches:
            proposal = events[p_index]
            gt_start, gt_end = truth[t_index]
            target = np.asarray([
                (proposal["start"] - gt_start) / STEP,
                (proposal["end"] - gt_end) / STEP,
            ], dtype=np.float32)
            patch = build_patch(
                record["h"], z, record["weights20"],
                proposal["frame_start"], proposal["frame_end"], tau, proposal["duration"],
            )
            proposal["gt_index"] = int(t_index)
            proposal["fixed_iou05"] = float(iou)
            examples.append((proposal["proposal_id"], target, patch))
    return examples


@torch.inference_mode()
def extract_detector_features(model, data, selected_uids, tau, output):
    index_of = {uid: i for i, uid in enumerate(data.uids)}
    records, h_blocks, z_blocks, uids = [], [], [], []
    for uid in selected_uids:
        row = data.get_record(index_of[uid], 0)
        batch = fine_collate([row])
        final, outputs, context = model(batch, return_context=True)
        count = len(data.fine[uid])
        h = context[0, :count].float().cpu().numpy()
        z = final[0, :count].float().cpu().numpy()
        records.append({"uid": uid, "labels20": data.fine[uid],
                        "weights20": row["fine_weights"].numpy(),
                        "duration": float(row["duration"]), "h": h, "scores20": z})
        h_blocks.append(h.astype(np.float16)); z_blocks.append(z)
        uids.append(uid)
    np.savez_compressed(
        output,
        h=np.concatenate(h_blocks), z=np.concatenate(z_blocks),
        uids=np.asarray(uids),
        offsets=np.r_[0, np.cumsum([len(x["labels20"]) for x in records])],
        labels20=np.concatenate([x["labels20"] for x in records]),
        weights20=np.concatenate([x["weights20"] for x in records]),
        durations=np.asarray([x["duration"] for x in records]),
    )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=("A", "B", "B1"), required=True)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--pilot-data", required=True, type=Path)
    parser.add_argument("--eval-data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    configured_seed(args.seed, 2)
    detector = PilotModel(args.detector, args.seed)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    detector.load_state_dict(payload["model_state_dict"], strict=True)
    detector.to(args.device).eval()
    for parameter in detector.parameters():
        parameter.requires_grad_(False)
    sample = read_json(args.pilot_data / "sample_audit.json")
    label_version = sample.get("labels20_sha256") or sample["train"]["labels20_sha256"]
    train_data = detector_dataset(args.cache, "train", args.seed)
    dev_data = detector_dataset(args.cache, "dev", args.seed)
    train_records = extract_detector_features(detector, train_data, sample["train"]["uids"], args.threshold,
                                              args.output / "train_features.npz")
    dev_records = extract_detector_features(detector, dev_data, sample["dev"]["uids"], args.threshold,
                                            args.output / "dev_features.npz")
    train_pred = [r["scores20"] for r in train_records]
    dev_pred = [r["scores20"] for r in dev_records]
    train_candidates = candidate_list(train_records, train_pred, args.threshold)
    dev_candidates = candidate_list(dev_records, dev_pred, args.threshold)
    attach_matches(train_records, train_candidates)
    dev_match_groups = attach_matches(dev_records, dev_candidates)
    training = matched_training_examples(train_records, train_pred, train_candidates, args.threshold)
    if not training:
        raise RuntimeError("No matched training candidates")
    targets = np.stack([item[1] for item in training]).astype(np.float32)
    r1_start, r1_end = float(np.median(targets[:, 0])), float(np.median(targets[:, 1]))
    raws, probs, clipped, masks, rels, scalars = [], [], [], [], [], []
    for _, _, patch in training:
        raws.append(patch[0]); probs.append(patch[1]); clipped.append(patch[2])
        masks.append(patch[3]); rels.append(patch[4]); scalars.append(patch[5])
    tensors = [
        torch.from_numpy(np.stack(raws)), torch.from_numpy(np.stack(probs)),
        torch.from_numpy(np.stack(clipped)), torch.from_numpy(np.stack(masks)),
        torch.from_numpy(np.stack(rels)), torch.from_numpy(np.stack(scalars)),
        torch.from_numpy(targets),
    ]
    loader = DataLoader(TensorDataset(*tensors), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    model = REBRNet().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    dev_patches, dev_tensors = prepare_patches(dev_records, dev_match_groups, args.threshold)
    dev_grouped = {record["uid"]: [] for record in dev_records}
    for proposal in dev_patches:
        dev_grouped[proposal["uid"]].append(proposal)
    r0_groups, _, _ = apply_errors_to_candidates(
        dev_patches, np.zeros((len(dev_patches), 2), dtype=np.float32)
    )
    r1_groups, _, _ = apply_errors_to_candidates(
        dev_patches, np.tile(np.asarray([r1_start, r1_end]), (len(dev_patches), 1))
    )
    for record in dev_records:
        r0_groups.setdefault(record["uid"], [])
        r1_groups.setdefault(record["uid"], [])
    r0_main = evaluate_output(dev_records, r0_groups)
    r0_candidates = evaluate_output(dev_records, r0_groups, candidate_only=True)
    native_r0 = evaluate_report(dev_records, threshold=args.threshold)
    for ours, native, tolerance in (
        ("main_mask_event_f1_iou05", "event_f1_iou05_percent", 1e-8),
        ("duration_f1", "duration_f1_percent", 1e-8),
        ("real_duration_fpr", "real_duration_fpr_percent", 1e-8),
    ):
        if not math.isclose(r0_main[ours], native_r0[native], rel_tol=0.0, abs_tol=tolerance):
            raise AssertionError(f"R0 does not reproduce native {native}")
    r1_main = evaluate_output(dev_records, r1_groups)
    r1_candidates = evaluate_output(dev_records, r1_groups, candidate_only=True)
    for record in dev_records:
        original = decision_mask(record["scores20"], args.threshold)
        rebuilt = mask_from_candidates(
            [(p["start"], p["end"]) for p in dev_grouped.get(record["uid"], [])],
            len(record["labels20"]), record["duration"],
        )
        if not np.array_equal(original, rebuilt[:len(original)]):
            raise AssertionError(f"{record['uid']}: R0 candidate reconstruction changed mask")
    best = None
    best_full_metrics = None
    history = []
    stale = 0
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            losses = []
            for batch in loader:
                batch = [x.to(args.device) for x in batch]
                prediction = model(*batch[:-1])
                loss = F.smooth_l1_loss(prediction, batch[-1], beta=1.0)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
        else:
            losses = []
        inference_start = time.perf_counter()
        raw_errors = predict_errors(model, dev_tensors, args.device)
        inference_seconds = time.perf_counter() - inference_start
        r2_groups, r2_details, r2_fallback = apply_errors_to_candidates(dev_patches, raw_errors)
        for record in dev_records:
            r2_groups.setdefault(record["uid"], [])
        r2_main = evaluate_output(dev_records, r2_groups)
        r2_candidates = evaluate_output(dev_records, r2_groups, candidate_only=True)
        metrics = {
            "R0": {**r0_main, "candidates_only": r0_candidates},
            "R1": {**r1_main, "candidates_only": r1_candidates},
            "R2": {**r2_main, "candidates_only": r2_candidates},
        }
        compact = compact_metrics(metrics)
        row = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else None,
               "metrics": compact, "r2_fallback": r2_fallback,
               "dev_correction_inference_seconds": inference_seconds}
        history.append(row)
        if metrics["R2"]["real_duration_fpr"] <= 5.0:
            if best is None or (metrics["R2"]["main_mask_event_f1_iou05"], metrics["R2"]["main_mask_event_f1_iou075"]) > (
                best["metrics"]["R2"]["main_mask_event_f1_iou05"], best["metrics"]["R2"]["main_mask_event_f1_iou075"]):
                best = row
                best_full_metrics = metrics
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
        else:
            stale += 1
        print({"detector": args.detector, "epoch": epoch,
               "R2_event_f1": metrics["R2"]["main_mask_event_f1_iou05"],
               "R2_fpr": metrics["R2"]["real_duration_fpr"]}, flush=True)
        if stale >= args.patience:
            break
    if best is None:
        best = history[0]
        best_full_metrics = metrics
        best_state = {key: value.cpu().clone() for key, value in REBRNet().state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    best_errors = predict_errors(model, dev_tensors, args.device)
    best_groups, best_details, best_fallback = apply_errors_to_candidates(dev_patches, best_errors)
    for record in dev_records:
        best_groups.setdefault(record["uid"], [])
    boundary_summary = boundary_pair_summary(
        dev_records,
        {uid: [{**p, "corrected_start": q["corrected_start"], "corrected_end": q["corrected_end"]}
               for p, q in zip(dev_grouped[uid], best_groups[uid])]
         for uid in dev_grouped},
    )
    reasons = {}
    for item in best_details:
        if item["fallback_reason"]:
            reasons[item["fallback_reason"]] = reasons.get(item["fallback_reason"], 0) + 1
    save_json(args.output / "dev_candidates.json", best_details)
    save_json(args.output / "dev_boundary_pairs.json", boundary_summary)
    save_json(args.output / "dev_metrics.json", best_full_metrics)
    checkpoint = args.output / "rebr_best.pt"
    torch.save(
        {
            "state_dict": best_state,
            "epoch": best["epoch"],
            "threshold": args.threshold,
            "detector": args.detector,
            "seed": args.seed,
        },
        checkpoint,
    )
    save_json(args.output / "rebr_frozen_dev.json", {
        "detector": args.detector,
        "seed": args.seed,
        "best_epoch": best["epoch"],
        "threshold": args.threshold,
        "r1_offsets_frames": {"start": r1_start, "end": r1_end},
        "rebr_checkpoint_sha256": sha256(checkpoint),
        "dev_only_selection_complete": True,
        "eval_read": False,
    })
    summary = {
        "detector": args.detector,
        "detector_checkpoint": str(args.checkpoint.resolve()),
        "detector_checkpoint_sha256": sha256(args.checkpoint),
        "detector_seed": args.seed,
        "tau": args.threshold,
        "train_matched_candidates": len(training),
        "train_unmatched_candidates": len(train_candidates) - len(training),
        "dev_candidates": len(dev_candidates),
        "r1_offsets_frames": {"start": r1_start, "end": r1_end},
        "label_version": label_version,
        "feature_source": "Frozen WavLM Base Plus 6/9/12 + detector CNN-BiGRU context",
        "train_uid_sha256": sample["train"]["uid_order_sha256"],
        "dev_uid_sha256": sample["dev"]["uid_order_sha256"],
        "train_source_note": (
            f"Same detector predictions on {len(train_records)} train UIDs; non-OOF. "
            "The detector was trained on the full official TRAIN split."
        ),
        "target_zero_fraction": {
            "start": float((targets[:, 0] == 0).mean()),
            "end": float((targets[:, 1] == 0).mean()),
        },
        "training_target_outside_80ms": int(np.sum(np.abs(targets) > 4)),
        "raw_output_outside_80ms": int(np.sum(np.abs(best_errors) > 4)),
        "r0_mask_exact_reproduction": True,
        "r2_fallback_count": best_fallback,
        "r2_fallback_reasons": reasons,
        "boundary_pair_summary": boundary_summary,
        "candidate_counts": {
            "original": len(dev_candidates),
            "corrected": len(best_details),
        },
        "union_event_count_r2": sum(
            row["predicted_events"]
            for row in best_full_metrics["R2"]["per_recording"]
        ),
        "correction_inference_ms_per_candidate": (
            1000.0 * best["dev_correction_inference_seconds"] / max(1, len(dev_candidates))
        ),
        "best_epoch": best["epoch"],
        "selected_same_as_R0": best["epoch"] == 0 or not (
            best["metrics"]["R2"]["main_mask_event_f1_iou05"]
            > best["metrics"]["R0"]["main_mask_event_f1_iou05"] + 1e-10
        ),
        "best": best["metrics"],
        "history": history,
        "checkpoint_sha256": sha256(checkpoint),
        "training_source": "train predictions from the same detector; non-OOF pilot",
    }
    if args.eval_data is not None:
        eval_audit = read_json(args.eval_data / "sample_audit.json")
        eval_data = detector_dataset(args.cache, "eval", args.seed)
        eval_records = extract_detector_features(
            detector, eval_data, eval_audit["uids"], args.threshold,
            args.output / "eval_features.npz",
        )
        eval_predictions = [r["scores20"] for r in eval_records]
        eval_candidates = candidate_list(eval_records, eval_predictions, args.threshold)
        eval_match_groups = attach_matches(eval_records, eval_candidates)
        eval_patches, eval_tensors = prepare_patches(
            eval_records, eval_match_groups, args.threshold
        )
        eval_errors = predict_errors(model, eval_tensors, args.device)
        eval_r0, _, _ = apply_errors_to_candidates(
            eval_patches, np.zeros((len(eval_patches), 2), dtype=np.float32)
        )
        eval_r1, _, _ = apply_errors_to_candidates(
            eval_patches, np.tile(np.asarray([r1_start, r1_end]), (len(eval_patches), 1))
        )
        eval_r2, eval_details, eval_fallback = apply_errors_to_candidates(
            eval_patches, eval_errors
        )
        for record in eval_records:
            eval_r0.setdefault(record["uid"], [])
            eval_r1.setdefault(record["uid"], [])
            eval_r2.setdefault(record["uid"], [])
        eval_metrics = {}
        for mode, groups in (("R0", eval_r0), ("R1", eval_r1), ("R2", eval_r2)):
            eval_metrics[mode] = {
                "main_mask": evaluate_output(eval_records, groups),
                "candidates_only": evaluate_output(eval_records, groups, candidate_only=True),
            }
        eval_pair_groups = {
            uid: [{**p, "corrected_start": q["corrected_start"], "corrected_end": q["corrected_end"]}
                  for p, q in zip(eval_match_groups[uid], eval_r2[uid])]
            for uid in eval_match_groups
        }
        eval_boundary = boundary_pair_summary(eval_records, eval_pair_groups)
        save_json(args.output / "eval_metrics.json", eval_metrics)
        save_json(args.output / "eval_candidates.json", eval_details)
        save_json(args.output / "eval_boundary_pairs.json", eval_boundary)
        save_json(args.output / "eval_open.json", {
            "frozen_dev_sha256": sha256(args.output / "rebr_frozen_dev.json"),
            "rebr_checkpoint_sha256": sha256(checkpoint),
            "eval_audit_sha256": sha256(args.eval_data / "audit.json"),
            "threshold_recalibration": False,
            "model_selection_after_eval": False,
        })
        summary["eval"] = {
            mode: {
                group: {
                    key: value
                    for key, value in values.items()
                    if key != "per_recording"
                }
                for group, values in groups.items()
            }
            for mode, groups in eval_metrics.items()
        }
        summary["eval_boundary_pair_summary"] = eval_boundary
        summary["eval_candidate_counts"] = {
            "original": len(eval_candidates),
            "corrected": len(eval_details),
            "union_events_r2": sum(
                row["predicted_events"]
                for row in eval_metrics["R2"]["main_mask"]["per_recording"]
            ),
        }
        summary["eval_fallback_count"] = eval_fallback
    save_json(args.output / "history.json", history)
    save_json(args.output / "config.json", {
        "detector": args.detector, "seed": args.seed, "tau": args.threshold,
        "epochs": args.epochs, "batch_size": args.batch_size, "patience": args.patience,
        "lr": args.lr, "weight_decay": 1e-4, "gradient_clip": 5.0,
        "feature_positions": 36, "feature_projection_dim": 16,
        "mlp": [722, 128, 64, 2], "dropout": 0.1,
    })
    save_json(args.output / "summary.json", summary)
    raise SystemExit(0)


if __name__ == "__main__":
    main()
