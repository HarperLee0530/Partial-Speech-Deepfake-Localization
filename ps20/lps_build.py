"""Build a frozen native-20ms LPS evaluation dataset from the reduced manifest."""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from .common import manifest_hash, save_json, sha256


def _sha_dict(mapping):
    digest = hashlib.sha256()
    for uid in sorted(mapping):
        value = np.asarray(mapping[uid], dtype=np.int8)
        digest.update(uid.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _events(mask):
    delta = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(delta == 1), np.flatnonzero(delta == -1)))


def build(manifest_path, lps_root, output, aligned_audio_root):
    manifest_path, lps_root, output, aligned_audio_root = map(
        Path, (manifest_path, lps_root, output, aligned_audio_root)
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("split") != "lps" or manifest.get("statistical_role") != "test; never tune on these results":
        raise ValueError("Expected reduced LPS test-only manifest")
    uids = list(manifest["utterance_ids"])
    if len(uids) != int(manifest["count"]) or len(set(uids)) != len(uids):
        raise ValueError("Invalid or duplicate LPS UID list")
    label_path = lps_root / "segment_labels" / "cf_seglab_0.02.npy"
    if sha256(label_path) != manifest["label_files"]["cf_seglab_0.02.npy"]["sha256"]:
        raise ValueError("LPS 20ms label archive hash mismatch")
    raw_labels = np.load(label_path, allow_pickle=True).item()
    if set(raw_labels) != set(uids):
        raise ValueError("LPS manifest/label UID sets differ")

    output.mkdir(parents=True)
    (output / "manifests").mkdir()
    (output / "labels20").mkdir()
    (output / "labels160_derived").mkdir()
    aligned_audio_root.mkdir(parents=True, exist_ok=True)
    fine_fake, coarse_official, records = {}, {}, []
    kinds, duration_bins = Counter(), Counter()
    total_seconds = 0.0
    verified_audio = 0
    tail_exact = tail_truncated = tail_padded = 0
    for uid in uids:
        audio = lps_root / "audio" / f"{uid}.wav"
        if not audio.is_file():
            raise FileNotFoundError(audio)
        expected_audio_sha = manifest["audio_files"][uid]["sha256"]
        if sha256(audio) != expected_audio_sha:
            raise ValueError(f"{uid}: LPS audio hash mismatch")
        info = sf.info(audio)
        if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
            raise ValueError(f"{uid}: expected nonempty 16 kHz mono audio")
        official = np.asarray(raw_labels[uid])
        expected_n20 = math.floor(info.frames / 320)
        if (
            official.ndim != 1
            or abs(len(official) - expected_n20) > 1
            or not np.isin(official, (0, 1)).all()
        ):
            raise ValueError(f"{uid}: invalid native-20ms LPS labels")
        target_samples = len(official) * 320
        tail_delta = target_samples - info.frames
        if abs(tail_delta) >= 640:
            raise ValueError(f"{uid}: LPS label grid differs by at least 40ms")
        if tail_delta == 0:
            audio_for_eval = audio
            tail_exact += 1
        else:
            wave, sample_rate = sf.read(audio, dtype="float32")
            if sample_rate != info.samplerate or wave.ndim != 1:
                raise ValueError(f"{uid}: failed to read LPS waveform")
            if tail_delta < 0:
                wave = wave[:target_samples]
                tail_truncated += 1
            else:
                wave = np.pad(wave, (0, tail_delta))
                tail_padded += 1
            audio_for_eval = aligned_audio_root / f"{uid}.wav"
            sf.write(audio_for_eval, wave, 16000, subtype="PCM_16")
        fake = (1 - official).astype(np.uint8)
        fine_fake[uid] = fake
        padded = np.pad(fake, (0, (-len(fake)) % 8))
        grouped = padded.reshape(-1, 8)
        coarse_fake = grouped.any(axis=1)
        coarse_official[uid] = (1 - coarse_fake).astype(np.int8)
        ratio = float(fake.mean()) if len(fake) else 0.0
        kind = "genuine" if ratio == 0 else ("fully_fake" if ratio == 1 else "partial")
        kinds[kind] += 1
        for start, end in _events(fake):
            milliseconds = (end - start) * 20
            if milliseconds <= 40:
                name = "0_40ms"
            elif milliseconds <= 80:
                name = "40_80ms"
            elif milliseconds <= 160:
                name = "80_160ms"
            elif milliseconds <= 320:
                name = "160_320ms"
            elif milliseconds <= 640:
                name = "320_640ms"
            elif milliseconds <= 1000:
                name = "640_1000ms"
            else:
                name = "gt_1000ms"
            duration_bins[name] += 1
        total_seconds += target_samples / info.samplerate
        verified_audio += 1
        records.append(
            {
                "uid": uid,
                "split": "eval",
                "role": "lps",
                "samples": target_samples,
                "duration": target_samples / info.samplerate,
                "source_audio_samples": info.frames,
                "tail_alignment_samples": tail_delta,
                "effective_20ms_frames": int(len(fake)),
                "audio": str(audio_for_eval.resolve()),
                "labels_file": os.path.relpath(
                    (output / "labels160_derived" / "eval_seglab_0.16.npy").resolve(),
                    output / "manifests",
                ),
                "labels20_file": os.path.relpath(
                    (output / "labels20" / "eval.npz").resolve(),
                    output / "manifests",
                ),
            }
        )

    labels20_path = output / "labels20" / "eval.npz"
    coarse_path = output / "labels160_derived" / "eval_seglab_0.16.npy"
    np.savez_compressed(labels20_path, **fine_fake)
    np.save(coarse_path, coarse_official, allow_pickle=True)
    manifest_out = output / "manifests" / "eval.json"
    save_json(
        manifest_out,
        {
            "schema": "ps20_manifest_v1",
            "split": "eval",
            "dataset": "LPS",
            "count": len(records),
            "uid_order_sha256": manifest_hash(uids),
            "label_resolution_seconds": 0.02,
            "coarse_auxiliary_resolution_seconds": 0.16,
            "label_convention": "1=fake;0=real",
            "records": records,
        },
    )
    sample = {
        "schema": "lps20_frozen_eval_sample_v1",
        "dataset": "LlamaPartialSpoof reduced 5%",
        "source_manifest": str(manifest_path.resolve()),
        "source_manifest_sha256": sha256(manifest_path),
        "source_labels": str(label_path.resolve()),
        "source_labels_sha256": sha256(label_path),
        "recordings": len(records),
        "uids": uids,
        "uid_order_sha256": manifest_hash(uids),
        "labels20_sha256": sha256(labels20_path),
        "labels160_derived_sha256": sha256(coarse_path),
        "internal_label_direction": "1=fake;0=real",
        "source_label_direction": "1=real;0=fake",
        "mixture_counts": dict(sorted(kinds.items())),
        "event_counts_by_native20_duration": dict(sorted(duration_bins.items())),
        "duration_seconds": total_seconds,
        "tail_alignment": {
            "rule": "trim or zero-pad only final samples to match 20ms label count; labels are not resized",
            "exact": tail_exact,
            "truncated_final_samples": tail_truncated,
            "zero_padded_final_samples": tail_padded,
        },
        "audio_hashes_and_headers_verified": verified_audio,
        "statistical_role": "test; never tune on these results",
        "opened_after_frozen_dev": True,
    }
    save_json(output / "sample_audit.json", sample)
    save_json(
        output / "audit.json",
        {
            **sample,
            "splits": {
                "eval": {
                    "recordings": len(records),
                    "labels20_sha256": sample["labels20_sha256"],
                    "labels160_derived_sha256": sample["labels160_derived_sha256"],
                    "uid_order_sha256": sample["uid_order_sha256"],
                }
            },
            "passed": True,
        },
    )
    print(
        {
            "recordings": len(records),
            "uids": len(uids),
            "mixtures": dict(kinds),
            "duration_seconds": total_seconds,
            "labels20_sha256": sample["labels20_sha256"],
        },
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lps-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aligned-audio-root", type=Path, required=True)
    args = parser.parse_args()
    build(args.manifest, args.lps_root, args.output, args.aligned_audio_root)


if __name__ == "__main__":
    main()
