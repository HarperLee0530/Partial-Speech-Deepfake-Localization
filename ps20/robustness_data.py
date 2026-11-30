"""Build the fixed 300-recording EVAL subset and acoustic perturbation inputs."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags

from .common import manifest_hash, read_json, save_json, sha256

from cnn_ps.dual_features import FeatureData


CONDITIONS = {
    "clean": {"kind": "clean", "label": "Clean Audio"},
    "noise20": {
        "kind": "noise",
        "snr_db": 20.0,
        "label": "Gaussian Noise, SNR 20 dB",
    },
    "noise10": {
        "kind": "noise",
        "snr_db": 10.0,
        "label": "Gaussian Noise, SNR 10 dB",
    },
    "mp3_128": {"kind": "mp3", "bitrate_kbps": 128, "label": "MP3 128 kbps"},
    "mp3_64": {"kind": "mp3", "bitrate_kbps": 64, "label": "MP3 64 kbps"},
}
BIN_NAMES = (
    "0_40ms",
    "40_80ms",
    "80_160ms",
    "160_320ms",
    "320_640ms",
    "640_1000ms",
    "gt_1000ms",
)


def _events(mask):
    delta = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8))
    starts = np.flatnonzero(delta == 1)
    ends = np.flatnonzero(delta == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _bin_name(frame_count):
    ms = int(frame_count) * 20
    for name, edge in zip(BIN_NAMES, (40, 80, 160, 320, 640, 1000)):
        if ms <= edge:
            return name
    return BIN_NAMES[-1]


def _profile(labels):
    events = _events(labels)
    bins = Counter(_bin_name(end - start) for start, end in events)
    fake_ratio = float(np.asarray(labels, dtype=np.float32).mean())
    mixture = "genuine" if fake_ratio == 0 else (
        "fully_fake" if fake_ratio == 1 else "partial"
    )
    shortest = next((name for name in BIN_NAMES if bins[name]), "none")
    return mixture, shortest, bins


def _allocate(strata, target):
    sizes = {name: len(uids) for name, uids in strata.items() if uids}
    if target < len(sizes):
        raise ValueError("Sample size is smaller than the number of strata")
    allocation = {name: 1 for name in sizes}
    remaining = target - len(sizes)
    while remaining:
        capacities = {name: sizes[name] - allocation[name] for name in sizes}
        available = sum(capacities.values())
        if available <= 0:
            raise ValueError("Cannot allocate requested sample size")
        quotas = {
            name: remaining * capacities[name] / available for name in sizes
        }
        take = {
            name: min(capacities[name], int(np.floor(quotas[name])))
            for name in sizes
        }
        assigned = sum(take.values())
        if assigned == 0:
            ordered = sorted(
                sizes,
                key=lambda name: (quotas[name] - np.floor(quotas[name]), name),
                reverse=True,
            )
            take[ordered[0]] = 1
            assigned = 1
        for name in sizes:
            allocation[name] += take[name]
        remaining -= assigned
    return allocation


def sample_uids(reference, sample_size, seed):
    data = FeatureData(reference, split="eval", seed=666, verify_hashes=True)
    strata = defaultdict(list)
    profiles = {}
    index = {}
    for position, uid in enumerate(data.uids):
        mixture, shortest, bins = _profile(data.fine[uid])
        stratum = f"{mixture}:{shortest}"
        strata[stratum].append(uid)
        profiles[uid] = {
            "mixture": mixture,
            "shortest_event_bin": shortest,
            "event_bins": dict(bins),
            "event_count": int(sum(bins.values())),
            "fake_ratio": float(np.asarray(data.fine[uid], dtype=np.float32).mean()),
        }
        index[uid] = position
    allocation = _allocate(strata, sample_size)
    selected = set()
    selected_by_stratum = {}
    for stratum, count in allocation.items():
        ordered = sorted(
            strata[stratum],
            key=lambda uid: hashlib.sha256(f"{seed}:{uid}".encode()).hexdigest(),
        )
        chosen = ordered[:count]
        selected.update(chosen)
        selected_by_stratum[stratum] = chosen
    uids = [uid for uid in data.uids if uid in selected]
    if len(uids) != sample_size:
        raise AssertionError((len(uids), sample_size))
    event_counts = Counter()
    mixture_counts = Counter()
    for uid in uids:
        event_counts.update(profiles[uid]["event_bins"])
        mixture_counts[profiles[uid]["mixture"]] += 1
    audit = {
        "schema": "ps20_robustness_eval_sample_v1",
        "selection_unit": "recording",
        "selection_seed": seed,
        "sample_size": sample_size,
        "source_eval_recordings": len(data),
        "source_uid_order_sha256": manifest_hash(data.uids),
        "selected_uid_order_sha256": manifest_hash(uids),
        "uids": uids,
        "strata": {
            name: {"population": len(strata[name]), "selected": allocation[name]}
            for name in sorted(strata)
        },
        "selected_by_stratum": {
            name: sorted(uids_in_stratum, key=lambda uid: index[uid])
            for name, uids_in_stratum in sorted(selected_by_stratum.items())
        },
        "mixture_counts": dict(sorted(mixture_counts.items())),
        "event_counts_by_native20_duration": {
            name: int(event_counts[name]) for name in BIN_NAMES
        },
        "profiles": {uid: profiles[uid] for uid in uids},
        "source_audio": {uid: data.records[index[uid]]["audio"] for uid in uids},
        "selection_uses_model_outputs": False,
        "selection_uses_eval_labels_only_for_stratification": True,
    }
    return data, uids, audit


def _rng_for(uid, seed, condition):
    digest = hashlib.sha256(f"{seed}:{condition}:{uid}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _read_mono(path):
    wave, rate = sf.read(path, dtype="float32")
    if rate != 16000 or wave.ndim != 1:
        raise ValueError(f"{path}: expected mono 16 kHz audio")
    return wave


def _estimate_lag(reference, decoded, max_lag=800):
    limit = min(len(reference), len(decoded), 16000 * 4)
    left = reference[:limit]
    right = decoded[:limit]
    corr = correlate(left, right, mode="full", method="fft")
    lags = correlation_lags(len(left), len(right), mode="full")
    valid = np.abs(lags) <= max_lag
    if not valid.any():
        return 0
    return int(lags[valid][np.argmax(corr[valid])])


def _align(decoded, lag, target_length):
    if lag > 0:
        aligned = np.r_[np.zeros(lag, dtype=np.float32), decoded]
    elif lag < 0:
        aligned = np.r_[decoded[-lag:], np.zeros(-lag, dtype=np.float32)]
    else:
        aligned = decoded
    if len(aligned) < target_length:
        aligned = np.pad(aligned, (0, target_length - len(aligned)))
    return np.asarray(aligned[:target_length], dtype=np.float32)


def _snr(reference, estimate):
    signal = float(np.sum(reference.astype(np.float64) ** 2))
    error = float(np.sum((reference.astype(np.float64) - estimate.astype(np.float64)) ** 2))
    return float("inf") if error == 0 else 10 * np.log10(max(signal, 1e-20) / error)


def _mp3_roundtrip(source, output, bitrate, ffmpeg):
    mp3 = output.with_suffix(".mp3")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        f"{bitrate}k",
        str(mp3),
    ]
    subprocess.run(command, check=True)
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(mp3),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output),
        ],
        check=True,
    )
    return mp3


def make_condition(source, output, uid, seed, condition, config, ffmpeg):
    reference = _read_mono(source)
    target_length = len(reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    if config["kind"] == "clean":
        return source, {
            "source_samples": target_length,
            "decoded_samples": target_length,
            "detected_lag_samples": 0,
            "lag_corrected_samples": 0,
            "final_samples": target_length,
            "reconstruction_snr_db": None,
        }
    if config["kind"] == "noise":
        rng = _rng_for(uid, seed, condition)
        signal_rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
        noise_rms = signal_rms / (10 ** (float(config["snr_db"]) / 20))
        noisy = np.clip(
            reference + rng.standard_normal(len(reference)).astype(np.float32) * noise_rms,
            -1,
            1,
        )
        sf.write(output, noisy, 16000, subtype="PCM_16")
        written = _read_mono(output)
        return output, {
            "source_samples": target_length,
            "decoded_samples": len(written),
            "detected_lag_samples": 0,
            "lag_corrected_samples": 0,
            "final_samples": len(written),
            "reconstruction_snr_db": _snr(reference, written),
        }
    mp3 = _mp3_roundtrip(source, output, int(config["bitrate_kbps"]), ffmpeg)
    decoded = _read_mono(output)
    lag = _estimate_lag(reference, decoded)
    aligned = _align(decoded, lag, target_length)
    sf.write(output, aligned, 16000, subtype="PCM_16")
    final = _read_mono(output)
    mp3.unlink(missing_ok=True)
    return output, {
        "source_samples": target_length,
        "decoded_samples": len(decoded),
        "detected_lag_samples": lag,
        "lag_corrected_samples": -lag,
        "final_samples": len(final),
        "reconstruction_snr_db": _snr(reference, final),
    }


def _write_condition_data(data_root, uids, source_data, profiles, audit_audio):
    data_root.mkdir(parents=True, exist_ok=True)
    for name in ("manifests", "labels20", "labels160_derived"):
        (data_root / name).mkdir(exist_ok=True)
    labels20 = {
        uid: np.asarray(source_data.fine[uid], dtype=np.uint8).copy() for uid in uids
    }
    labels_path = data_root / "labels20" / "eval.npz"
    np.savez_compressed(labels_path, **labels20)
    labels160 = {}
    for uid in uids:
        fake = labels20[uid]
        padded = np.pad(fake, (0, (-len(fake)) % 8)).reshape(-1, 8)
        labels160[uid] = (1 - padded.any(axis=1)).astype(np.int8)
    labels160_path = data_root / "labels160_derived" / "eval_seglab_0.16.npy"
    np.save(labels160_path, labels160, allow_pickle=True)
    records = []
    source_by_uid = {
        record["uid"]: record for record in source_data.records if record["uid"] in uids
    }
    for uid in uids:
        source = source_by_uid[uid]
        audio = Path(audit_audio[uid]["audio"])
        info = sf.info(audio)
        records.append(
            {
                "uid": uid,
                "split": "eval",
                "role": "robustness_subset",
                "audio": str(audio.resolve()),
                "labels_file": str(labels160_path.resolve()),
                "labels20_file": str(labels_path.resolve()),
                "duration": info.frames / info.samplerate,
                "effective_20ms_frames": int(len(labels20[uid])),
                "source_audio": source["audio"],
                "mixture": profiles[uid]["mixture"],
                "shortest_event_bin": profiles[uid]["shortest_event_bin"],
            }
        )
    manifest = {
        "schema": "ps20_manifest_v1",
        "split": "eval",
        "dataset": "PartialSpoof robustness subset",
        "count": len(records),
        "uid_order_sha256": manifest_hash(uids),
        "label_resolution_seconds": 0.02,
        "coarse_auxiliary_resolution_seconds": 0.16,
        "label_convention": "1=fake;0=real",
        "records": records,
    }
    manifest_path = data_root / "manifests" / "eval.json"
    save_json(manifest_path, manifest)
    split_audit = {
        "recordings": len(uids),
        "uids": uids,
        "uid_order_sha256": manifest_hash(uids),
        "labels20_sha256": sha256(labels_path),
        "labels160_source_sha256": sha256(labels160_path),
        "mixture_counts": dict(
            sorted(Counter(profiles[uid]["mixture"] for uid in uids).items())
        ),
    }
    audit = {
        "schema": "ps20_robustness_data_audit_v1",
        "splits": {"eval": split_audit},
        "eval": split_audit,
        "label_direction": "1=fake;0=real",
        "uses_only_fixed_eval_uids": True,
    }
    save_json(data_root / "audit.json", audit)
    save_json(data_root / "sample_audit.json", {**audit, "uids": uids})
    return records


def prepare(
    eval_reference,
    output,
    work,
    sample_size,
    seed,
    ffmpeg,
    w0_checkpoint,
    b1_checkpoint,
):
    if not Path(ffmpeg).exists() and shutil.which(ffmpeg) is None:
        raise FileNotFoundError("ffmpeg is required for MP3 conditions")
    data, uids, sample_audit = sample_uids(eval_reference, sample_size, seed)
    output.mkdir(parents=True, exist_ok=True)
    sample_dir = output / "sample"
    sample_dir.mkdir(exist_ok=True)
    save_json(sample_dir / "sample_audit.json", sample_audit)
    save_json(
        sample_dir / "frozen_inputs.json",
        {
            "schema": "ps20_robustness_frozen_inputs_v1",
            "records": {
                "W0_666": {
                    "method": "W0",
                    "seed": 666,
                    "best_path": str(w0_checkpoint.resolve()),
                    "checkpoint_sha256": sha256(w0_checkpoint),
                },
                "B1_666": {
                    "method": "B1",
                    "seed": 666,
                    "best_path": str(b1_checkpoint.resolve()),
                    "checkpoint_sha256": sha256(b1_checkpoint),
                },
            },
            "calibration": "Existing seed-666 DEV-frozen thresholds; no recalibration",
        },
    )
    work.mkdir(parents=True, exist_ok=True)
    condition_reports = {}
    for condition, config in CONDITIONS.items():
        audio_root = work / "audio" / condition
        condition_audit = {}
        for uid in uids:
            source = Path(sample_audit["source_audio"][uid])
            target = audio_root / f"{uid}.wav"
            audio, details = make_condition(
                source, target, uid, seed, condition, config, ffmpeg
            )
            condition_audit[uid] = {
                "audio": str(audio.resolve()),
                "source_sha256": sha256(source),
                "perturbed_sha256": sha256(audio),
                **details,
            }
        data_root = work / "data" / condition
        _write_condition_data(
            data_root,
            uids,
            data,
            sample_audit["profiles"],
            condition_audit,
        )
        condition_reports[condition] = {
            "label": config["label"],
            "config": config,
            "records": condition_audit,
            "all_lengths_preserved": all(
                value["final_samples"] == value["source_samples"]
                for value in condition_audit.values()
            ),
            "max_abs_lag_corrected_samples": max(
                abs(value["lag_corrected_samples"])
                for value in condition_audit.values()
            ),
        }
    save_json(output / "condition_audio_audit.json", condition_reports)
    return sample_audit, condition_reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--w0-checkpoint", type=Path, required=True)
    parser.add_argument("--b1-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    sample, conditions = prepare(
        args.eval_reference.resolve(),
        args.output.resolve(),
        args.work.resolve(),
        args.sample_size,
        args.seed,
        args.ffmpeg,
        args.w0_checkpoint,
        args.b1_checkpoint,
    )
    print(
        {
            "recordings": sample["sample_size"],
            "mixtures": sample["mixture_counts"],
            "events": sample["event_counts_by_native20_duration"],
            "conditions": {
                name: {
                    "lengths_preserved": report["all_lengths_preserved"],
                    "max_lag_samples": report["max_abs_lag_corrected_samples"],
                }
                for name, report in conditions.items()
            },
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
