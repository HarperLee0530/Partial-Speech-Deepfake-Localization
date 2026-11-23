from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
LEGACY_CODE = REPO / "experiments" / "wavlm_ablation_ab_20261119" / "code"
if str(LEGACY_CODE) not in sys.path:
    sys.path.insert(0, str(LEGACY_CODE))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_hash(uids):
    return hashlib.sha256("\n".join(uids).encode("utf-8")).hexdigest()


def state_digest(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def configured_seed(seed, threads=4):
    if threads <= 0:
        raise ValueError("threads must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device: {requested}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return requested


def code_hashes():
    names = (
        "common.py",
        "data_build.py",
        "losses.py",
        "model.py",
        "train.py",
    )
    base = Path(__file__).resolve().parent
    result = {
        name: sha256(base / name)
        for name in names
        if (base / name).is_file()
    }
    dependencies = {
        "salf/model.py": REPO / "salf" / "model.py",
        "cnn_ps/train_wavlm_multilayer.py": LEGACY_CODE / "cnn_ps" / "train_wavlm_multilayer.py",
        "cnn_ps/wavlm_multilayer.py": LEGACY_CODE / "cnn_ps" / "wavlm_multilayer.py",
        "cnn_ps/wavlm_frontend.py": LEGACY_CODE / "cnn_ps" / "wavlm_frontend.py",
        "cnn_ps/wavlm_backend.py": LEGACY_CODE / "cnn_ps" / "wavlm_backend.py",
        "cnn_ps/dual_resolution.py": LEGACY_CODE / "cnn_ps" / "dual_resolution.py",
        "cnn_ps/backbone.py": LEGACY_CODE / "cnn_ps" / "backbone.py",
        "cnn_ps/finetune.py": LEGACY_CODE / "cnn_ps" / "finetune.py",
    }
    result.update(
        {name: sha256(path) for name, path in dependencies.items() if path.is_file()}
    )
    return result


def environment_summary():
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count(),
        "device_names": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
        "cwd": os.getcwd(),
    }

