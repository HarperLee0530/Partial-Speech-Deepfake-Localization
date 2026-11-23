"""Build one auditable native-20ms PS experiment dataset.

The official NPY convention is 1=real. Training code receives 1=fake. The
160ms auxiliary labels are always derived from the same 20ms labels using
any(fake) over each true duration window. The supplied legacy 160ms file is
read only for an equality audit.
"""
from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from .common import manifest_hash, save_json, sha256


ROLE_MARKER = {"train": "T", "dev": "D", "eval": "E"}


def _official_labels(path, uid):
    values = np.load(path, allow_pickle=True)
    if not isinstance(values, np.ndarray) or values.shape != ():
        raise ValueError(f"{path}: expected one UID-keyed NPY dictionary")
    mapping = values.item()
    if uid not in mapping:
        raise KeyError(f"{path}: missing {uid}")
    labels = np.asarray(mapping[uid])
    if labels.ndim != 1 or not len(labels) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"{path}:{uid}: labels must be nonempty binary values")
    return labels.astype(np.int8)


def _derive_coarse(fine_fake):
    if fine_fake.ndim != 1 or not len(fine_fake) or not np.isin(fine_fake, (0, 1)).all():
        raise ValueError("20ms labels must be nonempty and binary")
    count = math.ceil(len(fine_fake) / 8)
    coarse = np.zeros(count, dtype=np.int8)
    for index in range(count):
        coarse[index] = int(np.asarray(fine_fake[index * 8:(index + 1) * 8]).any())
    return coarse


def _audio_info(path):
    info = sf.info(str(path))
    if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
        raise ValueError(f"{path}: expected nonempty mono 16kHz audio")
    return info


def build(source, fixed_ids, output):
    source, fixed_ids, output = map(Path, (source, fixed_ids, output))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    fixed = __import__("json").loads(fixed_ids.read_text(encoding="utf-8-sig"))

    role_names = ["train_detector", "train_edit", "dev", "eval"]
    if (source / "manifests" / "train_review.json").is_file():
        role_names.insert(2, "train_review")
    role_manifests = {
        role: __import__("json").loads(
            (source / "manifests" / f"{role}.json").read_text(encoding="utf-8-sig")
        )
        for role in role_names
    }
    role_cache = {}
    for role, payload in role_manifests.items():
        label_split = "train" if role.startswith("train_") else role
        labels20_path = source / role / "segment_labels" / f"{label_split}_seglab_0.02.npy"
        labels160_path = source / role / "segment_labels" / f"{label_split}_seglab_0.16.npy"
        role_cache[role] = {
            "uids": list(payload["utterance_ids"]),
            "labels20_path": labels20_path,
            "labels160_path": labels160_path,
            "labels20": np.load(labels20_path, allow_pickle=True).item(),
            "labels160": np.load(labels160_path, allow_pickle=True).item(),
        }

    splits = {
        split: list(fixed[split])
        for split in ("train", "dev", "eval")
    }
    all_uids = [entry["uid"] for split in splits.values() for entry in split]
    if len(all_uids) != len(set(all_uids)):
        raise ValueError("UID overlap across train/dev/eval")

    labels20_dir = output / "labels20"
    labels160_dir = output / "labels160_derived"
    manifests_dir = output / "manifests"
    labels20_dir.mkdir(parents=True)
    labels160_dir.mkdir(parents=True)
    manifests_dir.mkdir(parents=True)

    audit = {
        "schema": "ps20_unified_dataset_v1",
        "source_root": str(source.resolve()),
        "fixed_ids": str(fixed_ids.resolve()),
        "fixed_ids_sha256": sha256(fixed_ids),
        "label_convention_source": "official NPY 1=real;0=fake",
        "label_convention_cache": "1=fake;0=real",
        "coarse_aggregation": "any(fake) across the 20ms cells assigned to each 160ms storage window",
        "uses_lps": False,
        "uses_train_review": False,
        "splits": {},
    }

    for split in ("train", "dev", "eval"):
        expected_roles = {
            entry["role"]
            for entry in splits[split]
        }
        if split != "train" and expected_roles != {split}:
            raise ValueError(f"{split}: unexpected roles {sorted(expected_roles)}")
        if split == "train" and expected_roles != {"train_detector", "train_edit"}:
            raise ValueError(f"train: unexpected roles {sorted(expected_roles)}")

        fine = {}
        coarse = {}
        records = []
        role_counts = Counter()
        legacy_coarse_mismatch = 0
        fractional_tail = 0
        total_duration = 0.0
        for entry in splits[split]:
            uid, role = entry["uid"], entry["role"]
            cache = role_cache[role]
            if uid not in cache["labels20"]:
                raise KeyError(f"{uid}: missing from {role} 20ms labels")
            audio = source / role / "audio" / f"{uid}.wav"
            info = _audio_info(audio)
            official_fine = _official_labels(cache["labels20_path"], uid)
            official_coarse = _official_labels(cache["labels160_path"], uid)
            fine_fake = (1 - official_fine).astype(np.uint8)
            if len(fine_fake) != math.ceil(info.frames / 320):
                raise ValueError(
                    f"{uid}: 20ms count {len(fine_fake)} != ceil({info.frames}/320)"
                )
            coarse_official_direction = (1 - _derive_coarse(fine_fake)).astype(np.int8)
            if not np.array_equal(coarse_official_direction, official_coarse):
                legacy_coarse_mismatch += 1
                raise ValueError(f"{uid}: derived 160ms labels differ from official 160ms")
            if len(fine_fake) != info.frames // 320:
                fractional_tail += 1
            fine[uid] = fine_fake
            coarse[uid] = coarse_official_direction
            total_duration += info.frames / info.samplerate
            role_counts[role] += 1
            records.append(
                {
                    "uid": uid,
                    "split": split,
                    "role": role,
                    "samples": info.frames,
                    "duration": info.frames / info.samplerate,
                    "effective_20ms_frames": int(fine_fake.size),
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

        labels20_path = labels20_dir / f"{split}.npz"
        labels160_path = labels160_dir / f"{split}_seglab_0.16.npy"
        np.savez_compressed(labels20_path, **fine)
        np.save(labels160_path, coarse, allow_pickle=True)
        manifest_path = manifests_dir / f"{split}.json"
        save_json(
            manifest_path,
            {
                "schema": "ps20_manifest_v1",
                "split": split,
                "count": len(records),
                "uid_order_sha256": manifest_hash([row["uid"] for row in records]),
                "label_resolution_seconds": 0.02,
                "coarse_auxiliary_resolution_seconds": 0.16,
                "label_convention": "1=fake;0=real",
                "records": records,
            },
        )
        audit["splits"][split] = {
            "recordings": len(records),
            "roles": dict(sorted(role_counts.items())),
            "duration_seconds": total_duration,
            "fractional_final_20ms_cells": fractional_tail,
            "labels20_file": labels20_path.name,
            "labels20_sha256": sha256(labels20_path),
            "labels160_derived_file": labels160_path.name,
            "labels160_derived_sha256": sha256(labels160_path),
            "manifest_file": manifest_path.name,
            "manifest_sha256": sha256(manifest_path),
            "uid_order_sha256": manifest_hash([row["uid"] for row in records]),
            "legacy_160_mismatches": legacy_coarse_mismatch,
            "audio_headers_verified": len(records),
        }

    roles = {role: set(data["uids"]) for role, data in role_cache.items()}
    overlaps = {}
    names = list(roles)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlaps[f"{left}&{right}"] = len(roles[left] & roles[right])
    audit["role_uid_overlaps"] = overlaps
    audit["passed"] = all(
        row["legacy_160_mismatches"] == 0
        for row in audit["splits"].values()
    )
    save_json(output / "audit.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--fixed-ids", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = build(args.source, args.fixed_ids, args.output)
    print(
        {
            "passed": result["passed"],
            "splits": {
                split: {
                    "recordings": row["recordings"],
                    "labels20_sha256": row["labels20_sha256"],
                    "labels160_derived_sha256": row["labels160_derived_sha256"],
                }
                for split, row in result["splits"].items()
            },
        },
        flush=True,
    )


if __name__ == "__main__":
    main()

