"""Synthetic checks for REBR boundary, candidate and mask semantics."""
from __future__ import annotations

import numpy as np
import torch

from .rebr import (
    REBRNet,
    apply_correction,
    build_patch,
    candidate_list,
    evaluate_output,
    mask_from_candidates,
)


def _record(uid, labels, z=None, duration=None):
    labels = np.asarray(labels, dtype=np.uint8)
    duration = float(duration if duration is not None else len(labels) * .02)
    return {
        "uid": uid,
        "labels20": labels,
        "scores20": np.asarray(
            z if z is not None else labels.astype(np.float32) * 2 - 1,
            dtype=np.float32,
        ),
        "weights20": np.asarray([
            max(0.0, min((i + 1) * .02, duration) - i * .02)
            for i in range(len(labels))
        ], dtype=np.float32),
        "h": np.zeros((len(labels), 256), dtype=np.float32),
        "duration": duration,
    }


def check_correction():
    interval = (.4, .6)
    failed, reason, value = apply_correction(interval, 1.0, -1.0, 1.0)
    assert not failed and reason is None
    assert np.allclose(value, (.38, .62))
    failed, _, value = apply_correction(interval, 100.0, -100.0, 1.0)
    assert np.allclose(value, (.32, .68))
    assert not failed
    return True


def check_zero_and_tail():
    records = [_record("tail", [0, 1, 0], duration=.045)]
    candidates = candidate_list(records, [records[0]["scores20"]], .5)
    rebuilt = mask_from_candidates(
        [(p["start"], p["end"]) for p in candidates], 3, .045
    )
    assert np.array_equal(rebuilt, [False, True, False])
    result = evaluate_output(
        records, {"tail": candidates}
    )
    assert result["event_bins"]["0_40ms"]["truth"] == 1
    return True


def check_one_frame_and_gap():
    records = [
        _record("single", [1], duration=.02),
        _record("gap", [1, 0, 1]),
        _record("empty", [0, 0]),
    ]
    predictions = [r["scores20"] for r in records]
    proposals = candidate_list(records, predictions, .5)
    grouped = {uid: [] for uid in ("single", "gap", "empty")}
    for proposal in proposals:
        grouped[proposal["uid"]].append(proposal)
    assert len(grouped["single"]) == 1
    assert len(grouped["gap"]) == 2
    assert len(grouped["empty"]) == 0
    result = evaluate_output(records, grouped)
    assert result["main_mask_event_f1_iou05"] == 100.0
    return True


def check_patch_and_model_do_not_need_truth():
    h = torch.randn(8, 256).numpy()
    z = torch.randn(8).numpy()
    widths = np.full(8, .02, dtype=np.float32)
    patch = build_patch(h, z, widths, 1, 5, 0.0, .16)
    assert patch[0].shape == (36, 256)
    assert patch[1].shape == (36,)
    tensors = [torch.from_numpy(x).unsqueeze(0) for x in patch]
    model = REBRNet().eval()
    with torch.no_grad():
        output = model(*tensors)
    assert output.shape == (1, 2)
    assert torch.count_nonzero(output) == 0
    return True


def check_edges_and_empty():
    records = [
        _record("left", [1, 1, 0]),
        _record("right", [0, 1, 1]),
        _record("empty", [0, 0, 0]),
    ]
    predictions = [r["scores20"] for r in records]
    proposals = candidate_list(records, predictions, .5)
    grouped = {uid: [] for uid in ("left", "right", "empty")}
    for proposal in proposals:
        grouped[proposal["uid"]].append(
            dict(proposal, corrected_start=proposal["start"], corrected_end=proposal["end"])
        )
    result = evaluate_output(records, grouped)
    assert result["main_mask_event_f1_iou05"] == 100.0
    assert result["event_bins"]["0_40ms"]["recall"] == 100.0
    return True


def check_long_event_bin():
    record = _record("long", [1] * 60)
    candidate = candidate_list([record], [record["scores20"]], .5)[0]
    result = evaluate_output(
        [record], {"long": [{**candidate, "corrected_start": candidate["start"],
                             "corrected_end": candidate["end"]}]}
    )
    assert result["event_bins"]["gt_1000ms"]["truth"] == 1
    assert result["event_bins"]["gt_1000ms"]["recall"] == 100.0
    return True


def main():
    result = {
        "direction_and_clip": check_correction(),
        "tail_and_single": check_zero_and_tail(),
        "one_frame_gap_empty": check_one_frame_and_gap(),
        "patch_without_truth": check_patch_and_model_do_not_need_truth(),
        "recording_edges": check_edges_and_empty(),
        "gt_1000ms_bin": check_long_event_bin(),
    }
    assert all(result.values())
    print(result)


if __name__ == "__main__":
    main()

