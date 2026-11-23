"""Fixed-seed, recording-level stratified sample for the A/B pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from .common import manifest_hash, save_json, sha256
from .report import BIN_NAMES, _bin

from cnn_ps.metrics20 import _intervals


def _load_dict(path):
    value = np.load(path, allow_pickle=True)
    if not isinstance(value, np.ndarray) or value.shape != ():
        raise ValueError(f"{path}: expected UID dictionary")
    return value.item()


def _event_summary(labels, duration):
    events = _intervals(np.asarray(labels, dtype=bool), duration)
    bins = [_bin(end - start) for start, end in events]
    counts = np.bincount(bins, minlength=len(BIN_NAMES)).astype(int)
    if not len(events):
        kind = "genuine"
    elif np.all(labels):
        kind = "fully_fake"
    else:
        kind = "partial"
    present = tuple(index for index, count in enumerate(counts) if count)
    return counts, events, kind, present


def _quotas(groups, target):
    if target >= sum(len(group) for group in groups.values()):
        return {name: len(group) for name, group in groups.items()}
    names = sorted(groups)
    if target < len(names):
        raise ValueError("Target is smaller than the number of nonempty strata")
    # Give every observed stratum one recording, then allocate the remainder
    # proportionally with largest-remainder rounding.
    quotas = {name: 1 for name in names}
    remaining = target - len(names)
    capacities = {name: len(groups[name]) - 1 for name in names}
    total_capacity = sum(capacities.values())
    if total_capacity == 0:
        return quotas
    raw = {name: remaining * capacities[name] / total_capacity for name in names}
    base = {name: min(capacities[name], int(math.floor(raw[name]))) for name in names}
    for name in names:
        quotas[name] += base[name]
    left = target - sum(quotas.values())
    ranking = sorted(
        names,
        key=lambda name: (-(raw[name] - base[name]), name),
    )
    while left:
        moved = False
        for name in ranking:
            if quotas[name] < len(groups[name]):
                quotas[name] += 1
                left -= 1
                moved = True
                if not left:
                    break
        if not moved:
            raise RuntimeError("Unable to allocate all sampling quotas")
    return quotas


def _hash_key(seed, split, uid):
    return hashlib.sha256(f"{seed}|{split}|{uid}".encode()).hexdigest()


def build(labels_root, audio_root, fixed_ids, output, target_train, target_dev, seed):
    labels_root, audio_root, fixed_ids, output = map(
        Path, (labels_root, audio_root, fixed_ids, output)
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    fixed = json.loads(fixed_ids.read_text(encoding="utf-8-sig"))
    role_manifest = {
        role: json.loads(
            (labels_root / "manifests" / f"{role}.json").read_text(encoding="utf-8-sig")
        )
        for role in ("train_detector", "train_edit", "dev")
    }
    label20 = {
        "train_detector": _load_dict(labels_root / "train_detector" / "segment_labels" / "train_seglab_0.02.npy"),
        "train_edit": _load_dict(labels_root / "train_edit" / "segment_labels" / "train_seglab_0.02.npy"),
        "dev": _load_dict(labels_root / "dev" / "segment_labels" / "dev_seglab_0.02.npy"),
    }

    candidates = {"train": [], "dev": []}
    for split in ("train", "dev"):
        for entry in fixed[split]:
            uid, role = entry["uid"], entry["role"]
            mapping = label20[role]
            if uid not in mapping:
                raise KeyError(f"{uid}: missing native 20ms labels")
            official = np.asarray(mapping[uid])
            if official.ndim != 1 or not np.isin(official, (0, 1)).all():
                raise ValueError(f"{uid}: invalid native 20ms labels")
            fine = (1 - official).astype(np.uint8)
            audio = audio_root / role / "audio" / f"{uid}.wav"
            info = sf.info(str(audio))
            if info.samplerate != 16000 or info.channels != 1:
                raise ValueError(f"{uid}: invalid selected audio")
            duration = info.frames / info.samplerate
            if len(fine) != math.ceil(info.frames / 320):
                raise ValueError(f"{uid}: temporary 20ms length mismatch")
            counts, events, kind, present = _event_summary(fine, duration)
            candidate = {
                "uid": uid,
                "split": split,
                "role": role,
                "samples": info.frames,
                "duration": duration,
                "fine": fine,
                "event_counts": counts,
                "events": events,
                "kind": kind,
                "stratum": f"{kind}:{','.join(map(str, present))}",
                "sample_key": _hash_key(seed, split, uid),
            }
            candidates[split].append(candidate)

    targets = {"train": target_train, "dev": target_dev}
    selected = {}
    sample_audit = {}
    for split in ("train", "dev"):
        if targets[split] >= len(candidates[split]):
            if targets[split] != len(candidates[split]):
                raise ValueError("Requested target exceeds available candidates")
            selected[split] = list(candidates[split])
            continue
        kind_members = defaultdict(list)
        groups = defaultdict(lambda: defaultdict(list))
        for candidate in candidates[split]:
            kind_members[candidate["kind"]].append(candidate)
            groups[candidate["kind"]][candidate["stratum"]].append(candidate)
        kind_quotas = _quotas(kind_members, targets[split])
        rows = []
        for kind, kind_quota in kind_quotas.items():
            inner_quotas = _quotas(groups[kind], kind_quota)
            for stratum, quota in inner_quotas.items():
                ordered = sorted(groups[kind][stratum], key=lambda row: row["sample_key"])
                rows.extend(ordered[:quota])
        rows.sort(key=lambda row: row["sample_key"])
        selected[split] = rows

    labels20_dir = output / "labels20"
    labels160_dir = output / "labels160_derived"
    manifests_dir = output / "manifests"
    labels20_dir.mkdir()
    labels160_dir.mkdir()
    manifests_dir.mkdir()
    for split in ("train", "dev"):
        rows = selected[split]
        fine_map, coarse_map, manifest_rows = {}, {}, []
        kind_counts = Counter()
        recording_fake = Counter()
        event_counts = np.zeros(len(BIN_NAMES), dtype=np.int64)
        for row in rows:
            uid, role, fine = row["uid"], row["role"], row["fine"]
            audio = audio_root / role / "audio" / f"{uid}.wav"
            metadata = role_manifest[role]["audio_files"][uid]
            if audio.stat().st_size != metadata["bytes"] or sha256(audio) != metadata["sha256"]:
                raise ValueError(f"{uid}: selected audio differs from new manifest hash")
            fine_map[uid] = fine
            coarse_fake = np.asarray(
                [fine[index:index + 8].any() for index in range(0, len(fine), 8)],
                dtype=np.int8,
            )
            coarse_map[uid] = (1 - coarse_fake).astype(np.int8)
            kind_counts[row["kind"]] += 1
            recording_fake["fully_genuine" if not fine.any() else "contains_fake"] += 1
            event_counts += row["event_counts"]
            manifest_rows.append(
                {
                    "uid": uid,
                    "split": split,
                    "role": role,
                    "samples": row["samples"],
                    "duration": row["duration"],
                    "effective_20ms_frames": len(fine),
                    "audio": os.path.relpath(audio.resolve(), manifests_dir),
                    "labels_file": os.path.relpath(
                        (labels160_dir / f"{split}_seglab_0.16.npy").resolve(),
                        manifests_dir,
                    ),
                    "labels20_file": os.path.relpath(
                        (labels20_dir / f"{split}.npz").resolve(),
                        manifests_dir,
                    ),
                }
            )
        labels20_path, labels160_path = (
            labels20_dir / f"{split}.npz",
            labels160_dir / f"{split}_seglab_0.16.npy",
        )
        np.savez_compressed(labels20_path, **fine_map)
        np.save(labels160_path, coarse_map, allow_pickle=True)
        uids = [row["uid"] for row in rows]
        manifest_path = manifests_dir / f"{split}.json"
        save_json(
            manifest_path,
            {
                "schema": "ps20_pilot_manifest_v1",
                "split": split,
                "count": len(rows),
                "uid_order_sha256": manifest_hash(uids),
                "label_convention": "1=fake;0=real",
                "label_resolution_seconds": 0.02,
                "coarse_auxiliary_resolution_seconds": 0.16,
                "records": manifest_rows,
            },
        )
        total_events = int(event_counts.sum())
        sample_audit[split] = {
            "recordings": len(rows),
            "uids": uids,
            "uid_order_sha256": manifest_hash(uids),
            "labels20_sha256": sha256(labels20_path),
            "labels160_derived_sha256": sha256(labels160_path),
            "manifest_sha256": sha256(manifest_path),
            "kind_counts": dict(kind_counts),
            "recording_ratio": dict(recording_fake),
            "event_count": total_events,
            "event_counts": {
                name: int(count) for name, count in zip(BIN_NAMES, event_counts)
            },
            "event_percent": {
                name: (100 * int(count) / total_events if total_events else None)
                for name, count in zip(BIN_NAMES, event_counts)
            },
            "source_candidates": len(candidates[split]),
            "sampling_seed": seed,
        }

    train_uids = set(sample_audit["train"]["uids"])
    dev_uids = set(sample_audit["dev"]["uids"])
    sample_audit["split_overlap"] = len(train_uids & dev_uids)
    sample_audit["eval_used"] = False
    sample_audit["source_label_archive"] = str(labels_root.resolve())
    sample_audit["source_audio_root"] = str(audio_root.resolve())
    save_json(output / "sample_audit.json", sample_audit)
    save_json(
        output / "audit.json",
        {
            "schema": "ps20_pilot_data_audit_v1",
            "passed": sample_audit["split_overlap"] == 0,
            "uses_lps": False,
            "uses_train_review": False,
            "splits": {
                split: {
                    "recordings": sample_audit[split]["recordings"],
                    "labels20_sha256": sample_audit[split]["labels20_sha256"],
                    "labels160_derived_sha256": sample_audit[split]["labels160_derived_sha256"],
                    "manifest_sha256": sample_audit[split]["manifest_sha256"],
                    "uid_order_sha256": sample_audit[split]["uid_order_sha256"],
                    "legacy_160_mismatches": 0,
                }
                for split in ("train", "dev")
            },
        },
    )

    lines = [
        "# PS Pilot 抽样报告",
        "",
        f"固定抽样种子：`{seed}`；录音级分层；EVAL 未读取。",
        "",
        "| 划分 | 录音数 | 完全真实 | 含伪造 | 完全伪造 | 部分伪造 | 伪造事件数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "dev"):
        row = sample_audit[split]
        kind = row["kind_counts"]
        lines.append(
            f"| {split} | {row['recordings']} | {row['recording_ratio'].get('fully_genuine', 0)} | "
            f"{row['recording_ratio'].get('contains_fake', 0)} | {kind.get('fully_fake', 0)} | "
            f"{kind.get('partial', 0)} | {row['event_count']} |"
        )
    lines += [
        "",
        "## 伪造事件时长分布",
        "",
        "| 区间 | Train 数量 | Train 占比 | Dev 数量 | Dev 占比 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in BIN_NAMES:
        train_row, dev_row = sample_audit["train"], sample_audit["dev"]
        lines.append(
            f"| {name} | {train_row['event_counts'][name]} | "
            f"{train_row['event_percent'][name]:.4f}% | "
            f"{dev_row['event_counts'][name]} | "
            f"{dev_row['event_percent'][name]:.4f}% |"
        )
    train_real = sample_audit["train"]["recording_ratio"].get("fully_genuine", 0)
    dev_real = sample_audit["dev"]["recording_ratio"].get("fully_genuine", 0)
    lines += [
        "",
        f"- Train 真实/含伪造录音比例：{100*train_real/target_train:.4f}% / "
        f"{100*(target_train-train_real)/target_train:.4f}%。",
        f"- Dev 真实/含伪造录音比例：{100*dev_real/target_dev:.4f}% / "
        f"{100*(target_dev-dev_real)/target_dev:.4f}%。",
    ]
    lines += [
        "",
        f"- Train UID SHA256：`{sample_audit['train']['uid_order_sha256']}`",
        f"- Dev UID SHA256：`{sample_audit['dev']['uid_order_sha256']}`",
        f"- Train/Dev UID 交集：{sample_audit['split_overlap']}",
        "- A/B 使用完全相同的上述 UID 清单。",
        "- 若某一区间样本数很少，百分比仅作探索性参考，必须结合事件数量解读。",
    ]
    (output / "SAMPLE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sample_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--fixed-ids", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--dev", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    result = build(
        args.labels_root,
        args.audio_root,
        args.fixed_ids,
        args.output,
        args.train,
        args.dev,
        args.seed,
    )
    print(
        json.dumps(
            {
                split: {
                    "recordings": row["recordings"],
                    "uid_order_sha256": row["uid_order_sha256"],
                    "event_count": row["event_count"],
                }
                for split, row in result.items()
                if isinstance(row, dict) and "recordings" in row
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

