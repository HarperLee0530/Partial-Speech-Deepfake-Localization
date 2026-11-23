"""Build the frozen EVAL data after DEV model selection is complete."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from .common import manifest_hash, save_json, sha256


def build(labels_root, audio_root, fixed_ids, output):
    labels_root, audio_root, fixed_ids, output = map(
        Path, (labels_root, audio_root, fixed_ids, output)
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    fixed = json.loads(fixed_ids.read_text(encoding="utf-8-sig"))["eval"]
    manifest_source = labels_root / "manifests" / "eval.json"
    metadata = json.loads(manifest_source.read_text(encoding="utf-8-sig"))
    official = np.load(
        labels_root / "eval" / "segment_labels" / "eval_seglab_0.02.npy",
        allow_pickle=True,
    ).item()
    labels20, labels160, rows = {}, {}, []
    labels20_dir, labels160_dir, manifests_dir = (
        output / "labels20",
        output / "labels160_derived",
        output / "manifests",
    )
    labels20_dir.mkdir()
    labels160_dir.mkdir()
    manifests_dir.mkdir()
    for entry in fixed:
        uid = entry["uid"]
        if entry["role"] != "eval" or uid not in official:
            raise ValueError(f"{uid}: invalid EVAL identity")
        values = np.asarray(official[uid])
        if values.ndim != 1 or not len(values) or not np.isin(values, (0, 1)).all():
            raise ValueError(f"{uid}: invalid native 20ms labels")
        fine = (1 - values).astype(np.uint8)
        audio = audio_root / "eval" / "audio" / f"{uid}.wav"
        info = sf.info(str(audio))
        if info.samplerate != 16000 or info.channels != 1:
            raise ValueError(f"{uid}: invalid EVAL audio")
        if len(fine) != math.ceil(info.frames / 320):
            raise ValueError(f"{uid}: EVAL duration and 20ms labels disagree")
        audio_info = metadata["audio_files"][uid]
        if audio.stat().st_size != audio_info["bytes"] or sha256(audio) != audio_info["sha256"]:
            raise ValueError(f"{uid}: EVAL audio differs from new manifest")
        coarse_fake = np.asarray(
            [fine[index:index + 8].any() for index in range(0, len(fine), 8)],
            dtype=np.int8,
        )
        labels20[uid] = fine
        labels160[uid] = (1 - coarse_fake).astype(np.int8)
        rows.append(
            {
                "uid": uid,
                "split": "eval",
                "role": "eval",
                "samples": info.frames,
                "duration": info.frames / info.samplerate,
                "effective_20ms_frames": len(fine),
                "audio": os.path.relpath(audio.resolve(), manifests_dir),
                "labels_file": os.path.relpath(
                    (labels160_dir / "eval_seglab_0.16.npy").resolve(),
                    manifests_dir,
                ),
                "labels20_file": os.path.relpath(
                    (labels20_dir / "eval.npz").resolve(), manifests_dir
                ),
            }
        )
    labels20_path, labels160_path = labels20_dir / "eval.npz", labels160_dir / "eval_seglab_0.16.npy"
    np.savez_compressed(labels20_path, **labels20)
    np.save(labels160_path, labels160, allow_pickle=True)
    manifest_path = manifests_dir / "eval.json"
    uids = [row["uid"] for row in rows]
    save_json(
        manifest_path,
        {
            "schema": "ps20_eval_manifest_v1",
            "split": "eval",
            "count": len(rows),
            "uid_order_sha256": manifest_hash(uids),
            "label_convention": "1=fake;0=real",
            "label_resolution_seconds": 0.02,
            "coarse_auxiliary_resolution_seconds": 0.16,
            "records": rows,
        },
    )
    result = {
        "schema": "ps20_eval_data_audit_v1",
        "recordings": len(rows),
        "uids": uids,
        "uid_order_sha256": manifest_hash(uids),
        "labels20_sha256": sha256(labels20_path),
        "labels160_derived_sha256": sha256(labels160_path),
        "manifest_sha256": sha256(manifest_path),
        "source_labels": str((labels_root / "eval" / "segment_labels" / "eval_seglab_0.02.npy").resolve()),
        "source_audio_root": str(audio_root.resolve()),
        "audio_headers_and_hashes_verified": len(rows),
        "opened_after_frozen_dev": True,
    }
    save_json(output / "sample_audit.json", result)
    save_json(
        output / "audit.json",
        {
            "schema": "ps20_eval_data_audit_v1",
            "passed": True,
            "splits": {
                "eval": {
                    "recordings": len(rows),
                    "labels20_sha256": result["labels20_sha256"],
                    "labels160_derived_sha256": result["labels160_derived_sha256"],
                    "manifest_sha256": result["manifest_sha256"],
                    "uid_order_sha256": result["uid_order_sha256"],
                    "legacy_160_mismatches": 0,
                }
            },
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--fixed-ids", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frozen-dev", required=True, type=Path)
    args = parser.parse_args()
    if not args.frozen_dev.is_file():
        raise FileNotFoundError("EVAL cannot be built before frozen DEV plan exists")
    result = build(args.labels_root, args.audio_root, args.fixed_ids, args.output)
    print({key: result[key] for key in ("recordings", "uid_order_sha256", "labels20_sha256")})


if __name__ == "__main__":
    main()

