"""Build and audit the native-20ms reference and frozen-WavLM caches."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .common import read_json, save_json, sha256


def run(command, env=None):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(item) for item in command], check=True, env=env)


def build_split(args, split):
    channels = 3 if split == "train" else 1
    reference = args.cache / "reference" / split
    layers = args.cache / "layers" / split
    manifest = args.data / "manifests" / f"{split}.json"
    labels20 = args.data / "labels20" / f"{split}.npz"
    if not (reference / "complete.json").is_file():
        run(
            [
                sys.executable,
                "-B",
                "-m",
                "cnn_ps.dual_features",
                "--model-config",
                args.model_config,
                "--manifest",
                manifest,
                "--labels20",
                labels20,
                "--output",
                reference,
                "--split",
                split,
                "--channels",
                channels,
                "--cpu-threads",
                args.reference_threads,
            ]
        )
    if not (layers / "complete.json").is_file():
        environment = os.environ.copy()
        if split == "eval":
            if not args.frozen_plan:
                raise ValueError("EVAL WavLM cache requires --frozen-plan")
            environment["PS20_FROZEN_PLAN"] = str(args.frozen_plan.resolve())
        run(
            [
                sys.executable,
                "-B",
                "-m",
                "cnn_ps.wavlm_multilayer",
                "--reference",
                reference,
                "--model-folder",
                args.wavlm_model,
                "--output",
                layers,
                "--device",
                args.device,
                "--workers",
                args.wavlm_workers,
            ],
            env=environment,
        )


def audit(args):
    result = {
        "schema": "ps20_cache_audit_v1",
        "label_version": read_json(args.data / "audit.json")["splits"],
        "model": {
            "id": "microsoft/wavlm-base-plus",
            "folder": str(args.wavlm_model.resolve()),
            "weight_sha256": sha256(args.wavlm_model / "pytorch_model.bin"),
            "layers": [6, 9, 12],
        },
        "splits": {},
    }
    if args.frozen_plan is not None:
        result["frozen_plan"] = {
            "path": str(args.frozen_plan.resolve()),
            "sha256": sha256(args.frozen_plan),
        }
    for split in ("train", "dev", "eval"):
        reference = args.cache / "reference" / split / "complete.json"
        layers = args.cache / "layers" / split / "complete.json"
        if not reference.is_file() or not layers.is_file():
            continue
        ref = read_json(reference)
        ssl = read_json(layers)
        result["splits"][split] = {
            "recordings": ref["recordings"],
            "channels": ref["channels"],
            "reference_metadata_sha256": sha256(reference),
            "layers_metadata_sha256": sha256(layers),
            "labels20_sha256": ref["labels20_sha256"],
            "labels160_source_sha256": ref["labels160_source_sha256"],
            "features_sha256": ssl["features_sha256"],
            "uid_count": len(ref["uids"]),
            "effective_20ms_frames": int(sum(ref["lengths20"])),
        }
    save_json(args.cache / "audit.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--model-config", required=True, type=Path)
    parser.add_argument("--wavlm-model", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "eval"), required=True)
    parser.add_argument("--frozen-plan", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reference-threads", type=int, default=4)
    parser.add_argument("--wavlm-workers", type=int, default=2)
    args = parser.parse_args()
    args.data, args.cache = args.data.resolve(), args.cache.resolve()
    args.model_config, args.wavlm_model = args.model_config.resolve(), args.wavlm_model.resolve()
    for split in args.splits:
        build_split(args, split)
    audit(args)


if __name__ == "__main__":
    main()

