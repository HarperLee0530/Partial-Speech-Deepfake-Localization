"""Audit the fixed native-20ms data, manifests, labels, and WavLM caches."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .common import manifest_hash, read_json, save_json, sha256


def load_split(data, split, expected):
    manifest = read_json(data / "manifests" / f"{split}.json")
    records = manifest["records"]
    uids = [row["uid"] for row in records]
    if len(uids) != len(set(uids)):
        raise ValueError(f"{split}: duplicate UID")
    if len(uids) != expected["recordings"]:
        raise ValueError(f"{split}: count mismatch")
    if manifest_hash(uids) != expected["uid_order_sha256"]:
        raise ValueError(f"{split}: UID order hash mismatch")
    label_path = data / "labels20" / f"{split}.npz"
    if sha256(label_path) != expected["labels20_sha256"]:
        raise ValueError(f"{split}: 20ms label hash mismatch")
    coarse_path = data / "labels160_derived" / f"{split}_seglab_0.16.npy"
    if sha256(coarse_path) != expected["labels160_derived_sha256"]:
        raise ValueError(f"{split}: derived 160ms label hash mismatch")
    counts = Counter()
    total_fake_frames = 0
    total_frames = 0
    with np.load(label_path, allow_pickle=False) as labels:
        if set(labels.files) != set(uids):
            raise ValueError(f"{split}: label UID set mismatch")
        for row in records:
            uid = row["uid"]
            values = np.asarray(labels[uid])
            if (
                values.ndim != 1
                or not len(values)
                or values.size != int(row["effective_20ms_frames"])
                or not np.isin(values, (0, 1)).all()
            ):
                raise ValueError(f"{uid}: invalid or misaligned 20ms labels")
            fake = values.astype(bool)
            delta = np.diff(np.r_[False, fake, False].astype(np.int8))
            starts = np.flatnonzero(delta == 1)
            ends = np.flatnonzero(delta == -1)
            for start, end in zip(starts, ends):
                duration_ms = int(end - start) * 20
                if duration_ms <= 40:
                    counts["0_40"] += 1
                elif duration_ms <= 80:
                    counts["40_80"] += 1
                elif duration_ms <= 160:
                    counts["80_160"] += 1
                elif duration_ms <= 320:
                    counts["160_320"] += 1
                elif duration_ms <= 640:
                    counts["320_640"] += 1
                elif duration_ms <= 1000:
                    counts["640_1000"] += 1
                else:
                    counts["gt_1000"] += 1
            total_fake_frames += int(fake.sum())
            total_frames += int(fake.size)
    roles = Counter(row["role"] for row in records)
    fractional = sum(
        int(row["effective_20ms_frames"]) != int(np.ceil(row["samples"] / 320))
        for row in records
    )
    tail_fractional = sum(
        int(row["samples"]) % 320 != 0 for row in records
    )
    return {
        "recordings": len(records),
        "roles": dict(sorted(roles.items())),
        "uid_order_sha256": manifest_hash(uids),
        "labels20_sha256": expected["labels20_sha256"],
        "labels160_derived_sha256": expected["labels160_derived_sha256"],
        "label_value_domain": [0, 1],
        "label_direction": "1=fake, 0=real after official 1=real conversion",
        "event_counts_by_duration": dict(sorted(counts.items())),
        "total_fake_20ms_frames": total_fake_frames,
        "total_valid_20ms_frames": total_frames,
        "fractional_final_20ms_cells": tail_fractional,
        "label_length_violations": fractional,
        "audio_header_records_verified_in_existing_audit": len(records),
        "labels160_source": "any(fake) over each eight-frame group of the same native20 labels",
    }


def cache_split(cache, split, expected):
    reference_path = cache / "reference" / split / "complete.json"
    layers_path = cache / "layers" / split / "complete.json"
    if not reference_path.is_file() or not layers_path.is_file():
        return {"available": False}
    reference, layers = read_json(reference_path), read_json(layers_path)
    return {
        "available": True,
        "recordings": reference["recordings"],
        "uid_order_sha256": manifest_hash(reference["uids"]),
        "labels20_sha256": reference["labels20_sha256"],
        "labels20_matches_audit": reference["labels20_sha256"] == expected["labels20_sha256"],
        "labels160_derived_sha256_matches_audit": (
            expected["labels160_derived_sha256"]
            in reference["labels160_source_sha256"].values()
        ),
        "features_sha256": layers["features_sha256"],
        "model_sha256": layers["model_sha256"],
        "revision": layers["revision"],
        "reference_complete_sha256": sha256(reference_path),
        "layers_complete_sha256": sha256(layers_path),
        "effective_20ms_frames": int(sum(reference["lengths20"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--wavlm-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    full_sample = read_json(args.data / "sample_audit.json")
    full_build = read_json(args.data / "audit.json")
    eval_sample = read_json(args.eval_data / "sample_audit.json")
    eval_build = read_json(args.eval_data / "audit.json")

    splits = {
        "train": load_split(args.data, "train", full_sample["train"]),
        "dev": load_split(args.data, "dev", full_sample["dev"]),
        "eval": load_split(args.eval_data, "eval", eval_sample),
    }
    split_sets = {
        "train": set(read_json(args.data / "manifests" / "train.json")["records"][index]["uid"]
                     for index in range(len(read_json(args.data / "manifests" / "train.json")["records"]))),
        "dev": set(read_json(args.data / "manifests" / "dev.json")["records"][index]["uid"]
                   for index in range(len(read_json(args.data / "manifests" / "dev.json")["records"]))),
        "eval": set(read_json(args.eval_data / "manifests" / "eval.json")["records"][index]["uid"]
                    for index in range(len(read_json(args.eval_data / "manifests" / "eval.json")["records"]))),
    }
    overlaps = {
        "train_dev": len(split_sets["train"] & split_sets["dev"]),
        "train_eval": len(split_sets["train"] & split_sets["eval"]),
        "dev_eval": len(split_sets["dev"] & split_sets["eval"]),
    }
    if full_build.get("uses_lps") is not False or full_build.get("uses_train_review") is not False:
        raise ValueError("Unexpected LPS or train_review inclusion")
    if not full_build.get("passed") or not eval_build.get("passed"):
        raise ValueError("Existing data-build audit did not pass")
    if eval_sample.get("opened_after_frozen_dev") is not True:
        raise ValueError("EVAL was not marked as opened after a prior DEV freeze")
    wavlm_hash = sha256(args.wavlm_model / "pytorch_model.bin")
    report = {
        "schema": "ps20_csrpb_data_audit_v1",
        "splits": splits,
        "split_overlaps": overlaps,
        "uses_lps": full_build["uses_lps"],
        "uses_train_review": full_build["uses_train_review"],
        "eval_used_for_this_audit": "labels and header metadata only; not model selection",
        "eval_opened_after_frozen_dev": eval_sample["opened_after_frozen_dev"],
        "wavlm": {
            "path": str(args.wavlm_model.resolve()),
            "sha256": wavlm_hash,
            "expected_sha256": "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51",
            "revision": "4c66d4806a428f2e922ccfa1a962776e232d487b",
        },
        "cache": {
            split: cache_split(
                args.cache,
                split,
                full_sample[split] if split in full_sample else eval_sample,
            )
            for split in ("train", "dev", "eval")
        },
        "source_hashes": {
            "full_sample_audit": sha256(args.data / "sample_audit.json"),
            "full_build_audit": sha256(args.data / "audit.json"),
            "eval_sample_audit": sha256(args.eval_data / "sample_audit.json"),
            "eval_build_audit": sha256(args.eval_data / "audit.json"),
        },
    }
    report["passed"] = (
        (not any(overlaps.values()))
        and wavlm_hash == report["wavlm"]["expected_sha256"]
        and all(
            row["available"]
            and row["labels20_matches_audit"]
            and row["labels160_derived_sha256_matches_audit"]
            and row["model_sha256"] == wavlm_hash
            for row in report["cache"].values()
        )
    )
    save_json(args.output / "data_audit.json", report)
    print({"passed": report["passed"], "cache": report["cache"]}, flush=True)
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
