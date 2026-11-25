"""Pre-training checks for the paired B0/B1 CS-RPB experiment."""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import configured_seed, environment_summary, read_json, resolve_device, save_json, sha256
from .losses import training_loss
from .pilot_model import LocalScaleCrossAttention, PilotModel, SCALE_FACTORS
from .pilot_train import dataset, validate_cache

from cnn_ps.finetune import fine_collate
from cnn_ps.train_wavlm_multilayer import TrainingView


def tensor_digest(state, exclude=()):
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if name in exclude:
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def assert_finite_close(left, right, label, atol=0.0, rtol=0.0):
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise AssertionError(f"{label}: nonfinite values")
    difference = (left.float() - right.float()).abs()
    max_difference = float(difference.max()) if difference.numel() else 0.0
    if not torch.allclose(left.float(), right.float(), atol=atol, rtol=rtol):
        raise AssertionError(f"{label}: max difference {max_difference}")
    return max_difference


def synthetic_batch(device, seed=20261125):
    generator = torch.Generator().manual_seed(seed)
    time = 64
    features = torch.randn(2, 1, time, 2304, generator=generator)
    weights = torch.ones(2, time)
    lengths = torch.tensor([time, 56], dtype=torch.long)
    weights[1, 56:] = 0
    weights[1, 55] = 0.007
    return {
        "features": features.to(device),
        "fine_weights": weights.to(device),
        "lengths": lengths.to(device),
    }


def load_reference_model(path):
    spec = importlib.util.spec_from_file_location("csrpb_reference_882a079", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def full_model_outputs(model, batch):
    model.eval()
    with torch.no_grad():
        final, _, attention, _ = model(batch, collect_weights=True)
    return final, attention


def original_equivalence(reference_path, device, seed=666):
    reference = load_reference_model(reference_path)
    configured_seed(seed, 4)
    original = reference.PilotModel("B", seed).to(device)
    configured_seed(seed, 4)
    b0 = PilotModel("B0", seed).to(device)
    load = b0.load_state_dict(original.state_dict(), strict=True)
    batch = synthetic_batch(device)
    original_logits, original_attention = full_model_outputs(original, batch)
    b0_logits, b0_attention = full_model_outputs(b0, batch)
    return {
        "reference_source_sha256": sha256(reference_path),
        "load": {"missing": list(load.missing_keys), "unexpected": list(load.unexpected_keys)},
        "final_logit_max_abs_difference": assert_finite_close(
            original_logits, b0_logits, "original-vs-B0 final logits"
        ),
        "attention_max_abs_difference": assert_finite_close(
            original_attention, b0_attention, "original-vs-B0 attention"
        ),
    }


def paired_initialization(seeds):
    records = {}
    for seed in seeds:
        configured_seed(seed, 4)
        b0 = PilotModel("B0", seed)
        configured_seed(seed, 4)
        b1 = PilotModel("B1", seed)
        b0_state, b1_state = b0.state_dict(), b1.state_dict()
        bias_keys = {key for key in b1_state if ".relative_bias." in key}
        if set(b0_state) - set(b1_state):
            raise AssertionError("B1 unexpectedly lacks a B0 parameter")
        common_keys = set(b0_state)
        if set(b1_state) - bias_keys != common_keys:
            raise AssertionError("Unexpected non-bias B1 parameter")
        maximum = 0.0
        mismatches = []
        for key in sorted(common_keys):
            if not torch.equal(b0_state[key], b1_state[key]):
                mismatches.append(key)
            maximum = max(
                maximum,
                float((b0_state[key].float() - b1_state[key].float()).abs().max()),
            )
        if mismatches:
            raise AssertionError(f"Common initialization differs: {mismatches[:5]}")
        records[str(seed)] = {
            "common_tensor_count": len(common_keys),
            "common_state_sha256": tensor_digest(b0_state),
            "maximum_common_difference": maximum,
            "bias_keys": sorted(bias_keys),
            "all_bias_zero": all(torch.count_nonzero(b1_state[key]) == 0 for key in bias_keys),
        }
    return records


def checkpoint_zero_bias(checkpoint_path, device, seed=666):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    configured_seed(seed, 4)
    b0 = PilotModel("B0", seed).to(device)
    configured_seed(seed, 4)
    b1 = PilotModel("B1", seed).to(device)
    b0.load_state_dict(state, strict=True)
    load = b1.load_state_dict(state, strict=False)
    expected_missing = {
        f"multi.relative_bias.{index}"
        for index in range(len(SCALE_FACTORS))
    }
    if set(load.missing_keys) != expected_missing or load.unexpected_keys:
        raise AssertionError(f"Unexpected B0->B1 key difference: {load}")
    batch = synthetic_batch(device)
    b0_logits, b0_attention = full_model_outputs(b0, batch)
    b1_logits, b1_attention = full_model_outputs(b1, batch)
    logits_difference = assert_finite_close(
        b0_logits, b1_logits, "checkpoint B0-vs-zero-CS-RPB B1 logits"
    )
    attention_difference = assert_finite_close(
        b0_attention, b1_attention, "checkpoint B0-vs-zero-CS-RPB B1 attention"
    )

    b1.train()
    final, _ = b1(batch)
    loss = final.square().mean()
    loss.backward()
    gradients = [
        float(parameter.grad.detach().abs().max())
        for parameter in b1.multi.relative_bias
        if parameter.grad is not None
    ]
    if len(gradients) != 3 or not all(math.isfinite(value) for value in gradients):
        raise AssertionError(f"Invalid CS-RPB gradients: {gradients}")
    return {
        "checkpoint_sha256": sha256(checkpoint_path),
        "missing_keys": list(load.missing_keys),
        "unexpected_keys": list(load.unexpected_keys),
        "final_logit_max_abs_difference": logits_difference,
        "attention_max_abs_difference": attention_difference,
        "bias_gradient_max_abs": gradients,
        "bias_gradient_all_zero": all(value == 0.0 for value in gradients),
    }


def relative_index_check():
    rows = []
    for factor in SCALE_FACTORS:
        radius = 2
        length = (2 * radius + 1) * factor
        indices = LocalScaleCrossAttention.relative_indices(
            factor, factor, radius
        )
        minimum, maximum = int(indices.min()), int(indices.max())
        if minimum != 0 or maximum != length - 1:
            raise AssertionError(f"factor {factor}: range {minimum}..{maximum}")
        seen = set()
        for time in range(factor):
            for offset in range(-radius, radius + 1):
                position = offset + radius
                relative = int(indices[time, position])
                key = time // factor + offset
                direct_ms = 20 * (factor * (key + 0.5) - (time + 0.5))
                table_ms = 20 * relative - 10 * (length - 1)
                if direct_ms != table_ms:
                    raise AssertionError(
                        f"factor={factor} time={time} key={key}: "
                        f"direct={direct_ms} table={table_ms}"
                    )
                seen.add(relative)
        if len(seen) != length:
            raise AssertionError(f"factor {factor}: only {len(seen)} positions covered")
        rows.append(
            {
                "factor": factor,
                "table_length": length,
                "first_position": minimum,
                "last_position": maximum,
                "unique_positions": len(seen),
                "physical_min_ms": 20 * minimum - 10 * (length - 1),
                "physical_max_ms": 20 * maximum - 10 * (length - 1),
            }
        )
    factor = 8
    length = (2 * 2 + 1) * factor
    indices = LocalScaleCrossAttention.relative_indices(factor, factor, 2)
    first_same_token = 20 * int(indices[0, 2]) - 10 * (length - 1)
    last_same_token = 20 * int(indices[7, 2]) - 10 * (length - 1)
    if (first_same_token, last_same_token) != (70, -70):
        raise AssertionError((first_same_token, last_same_token))
    return {
        "scales": rows,
        "factor8_first_query_same_token_ms": first_same_token,
        "factor8_last_query_same_token_ms": last_same_token,
    }


def attention_mask_check(device):
    configured_seed(1001, 4)
    module = LocalScaleCrossAttention(temporal_bias=True).to(device).eval()
    time, batch_size = 72, 2
    features = torch.randn(batch_size, time, 256, device=device)
    weights = torch.ones(batch_size, time, device=device)
    lengths = torch.tensor([72, 57], dtype=torch.long, device=device)
    weights[1, 57:] = 0
    weights[1, 56] = 0.009
    with torch.no_grad():
        _, attention = module(features, weights, lengths)
    allowed = module.last_allowed
    if torch.count_nonzero(attention.masked_select(~allowed[:, :, None])) != 0:
        raise AssertionError("Masked token received nonzero attention")
    sums = attention.sum(-1)
    valid_queries = allowed.any(-1)[:, :, None, :].expand_as(sums)
    selected_sums = sums.masked_select(valid_queries)
    if not torch.allclose(
        selected_sums, torch.ones_like(selected_sums), atol=2e-6, rtol=0
    ):
        raise AssertionError("Valid query attention does not sum to one")
    if not torch.isfinite(attention).all() or not torch.isfinite(module.last_allowed).all():
        raise AssertionError("Invalid attention values")

    with torch.no_grad():
        for table in module.relative_bias:
            table.fill_(1e4)
        _, huge_attention = module(features, weights, lengths)
    huge_allowed = module.last_allowed
    if torch.count_nonzero(huge_attention.masked_select(~huge_allowed[:, :, None])) != 0:
        raise AssertionError("Large bias changed the forbidden-token mask")
    if not torch.isfinite(huge_attention).all():
        raise AssertionError("Large bias produced NaN/inf attention")

    # Empty candidate neighborhood: a query after the declared recording length.
    empty_weights = torch.ones(1, time, device=device)
    empty_lengths = torch.tensor([40], dtype=torch.long, device=device)
    empty_weights[:, 40:] = 0
    with torch.no_grad():
        residual, empty_attention = module(
            features[:1], empty_weights, empty_lengths
        )
    empty_allowed = module.last_allowed
    if not torch.all((empty_attention[:, :, 40:] == 0)):
        raise AssertionError("Invalid query received attention")
    if not torch.isfinite(residual).all():
        raise AssertionError("Invalid query produced nonfinite residual")
    return {
        "device": str(device),
        "masked_attention_nonzero": 0,
        "valid_attention_sum_max_error": float(
            (selected_sums - 1).abs().max()
        ),
        "huge_bias_masked_attention_nonzero": 0,
        "invalid_query_attention_nonzero": 0,
        "invalid_query_finite": True,
        "recording_edge_and_fractional_tail": True,
    }


def parameter_check():
    b0 = PilotModel("B0", 666)
    b1 = PilotModel("B1", 666)
    count = sum(parameter.numel() for parameter in b1.multi.relative_bias)
    if count != 280:
        raise AssertionError(count)
    if hasattr(b0.multi, "relative_bias") and b0.multi.relative_bias is not None:
        raise AssertionError("B0 unexpectedly has a trainable relative bias")
    total0 = sum(parameter.numel() for parameter in b0.parameters())
    total1 = sum(parameter.numel() for parameter in b1.parameters())
    if total1 - total0 != 280:
        raise AssertionError((total0, total1))
    return {
        "relative_bias_parameters": count,
        "b0_total_parameters": total0,
        "b1_total_parameters": total1,
        "difference": total1 - total0,
        "table_shapes": [list(parameter.shape) for parameter in b1.multi.relative_bias],
    }


def real_data_smoke(config_path, cache, output, device, seed=666):
    config = read_json(config_path)
    configured_seed(seed, 4)
    train_data = dataset(cache, "train", seed)
    validate_cache(train_data, "train", config)
    view = TrainingView(train_data, clean_only=False)
    view.epoch = 1
    loader = DataLoader(
        view,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        collate_fn=fine_collate,
        generator=torch.Generator().manual_seed(seed),
    )
    batch = next(iter(loader))
    model = PilotModel("B1", seed).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    final, outputs = model(batch)
    loss, parts = training_loss(final, outputs, batch, device, config["losses"])
    if not torch.isfinite(loss):
        raise AssertionError("Nonfinite real-data smoke loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    bias_gradients = [
        float(parameter.grad.abs().max())
        for parameter in model.multi.relative_bias
        if parameter.grad is not None
    ]
    optimizer.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.monotonic() - started
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "real_smoke_state.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "bias_gradients_after_step": bias_gradients,
        },
        state_path,
    )
    resumed = PilotModel("B1", seed).to(device).train()
    restored = torch.load(state_path, map_location="cpu", weights_only=False)
    resumed.load_state_dict(restored["model"], strict=True)
    resumed_optimizer = torch.optim.AdamW(
        resumed.parameters(), lr=1e-3, weight_decay=1e-4
    )
    resumed_optimizer.load_state_dict(restored["optimizer"])
    resumed_optimizer.zero_grad(set_to_none=True)
    resumed_final, resumed_outputs = resumed(batch)
    resumed_loss, _ = training_loss(
        resumed_final, resumed_outputs, batch, device, config["losses"]
    )
    resumed_loss.backward()
    if not torch.isfinite(resumed_loss):
        raise AssertionError("Resume smoke produced nonfinite loss")
    return {
        "recordings": len(train_data),
        "batch_size": len(batch["uids"]),
        "loss": float(loss.detach()),
        "loss_components": parts,
        "bias_gradients_after_first_step": bias_gradients,
        "bias_gradients_finite": all(math.isfinite(value) for value in bias_gradients),
        "resume_loss": float(resumed_loss.detach()),
        "resume_strict_load": True,
        "state_path": str(state_path),
        "state_sha256": sha256(state_path),
        "seconds": seconds,
        "cuda_peak_reserved_mib": (
            torch.cuda.max_memory_reserved() / 2**20
            if torch.cuda.is_available()
            else 0.0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--real-data-smoke", action="store_true")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    config = read_json(args.config)
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    report = {
        "schema": "ps20_csrpb_pretraining_checks_v1",
        "source_commit": config["source_commit"],
        "source_hashes": {
            "pilot_model.py": sha256(Path(__file__).with_name("pilot_model.py")),
            "pilot_train.py": sha256(Path(__file__).with_name("pilot_train.py")),
            "pilot_evaluate.py": sha256(Path(__file__).with_name("pilot_evaluate.py")),
            "test_evaluate.py": sha256(Path(__file__).with_name("test_evaluate.py")),
            "reference_pilot_model.py": sha256(args.reference_model),
            "salf_model.py": sha256(Path(__file__).resolve().parents[1] / "salf" / "model.py"),
        },
        "environment": environment_summary(),
        "parameter_check": parameter_check(),
        "relative_index_check": relative_index_check(),
        "paired_initialization": paired_initialization(seeds),
        "original_snapshot_equivalence": original_equivalence(
            args.reference_model, args.device
        ),
        "historical_checkpoint_zero_bias": checkpoint_zero_bias(
            args.checkpoint, args.device
        ),
        "duplicate_uid_check": {
            "train_uid_sha256_expected": config["data"]["train_uid_order_sha256"],
            "dev_uid_sha256_expected": config["data"]["dev_uid_order_sha256"],
        },
    }
    mask_checks = {}
    if torch.cuda.is_available():
        mask_checks["cuda"] = attention_mask_check(torch.device("cuda"))
    mask_checks["cpu"] = attention_mask_check(torch.device("cpu"))
    report["attention_mask_checks"] = mask_checks
    if args.real_data_smoke:
        if args.cache is None:
            parser.error("--cache is required with --real-data-smoke")
        report["real_data_smoke"] = real_data_smoke(
            args.config, args.cache, args.output, args.device
        )
    report["status"] = "passed"
    save_json(args.output / "checks.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
