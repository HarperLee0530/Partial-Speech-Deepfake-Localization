"""CPU-safe structural tests for the four-resolution implementation."""
from __future__ import annotations

import numpy as np
import torch

from .common import configured_seed, state_digest
from .losses import training_loss
from .model import FourResolutionFusion, PS20Model, adapter_fine_digest
from .pilot_model import PilotModel


def synthetic_batch():
    batch, time = 2, 32
    torch.manual_seed(7)
    features = torch.randn(batch, 1, time, 2304)
    widths = torch.full((batch, time), 0.02)
    widths[1, 24:] = 0
    lengths = torch.tensor([time, 24], dtype=torch.long)
    fine_labels = (torch.arange(time)[None, :] % 7 == 0).float().repeat(batch, 1)
    fine_labels[1, 24:] = 0
    coarse_labels = fine_labels.reshape(batch, -1, 8).amax(-1)
    coarse_weights = widths.reshape(batch, -1, 8).sum(-1)
    return {
        "features": features,
        "lengths": lengths,
        "fine_weights": widths,
        "fine_labels": fine_labels,
        "weights": coarse_weights,
        "labels": coarse_labels,
        "label_lengths": (lengths + 7) // 8,
        "uids": ["synthetic_a", "synthetic_b"],
        "durations": [0.64, 0.48],
        "lengths20": [32, 24],
    }


def check_fusion_math():
    batch = synthetic_batch()
    reference = torch.randn(2, 32, 256)
    weights = batch["fine_weights"]
    lengths = batch["lengths"]
    for mode in ("global", "dynamic"):
        torch.manual_seed(11)
        module = FourResolutionFusion(mode=mode).eval()
        with torch.no_grad():
            residual, alpha = module(reference, weights, lengths)
        assert residual.shape == (2, 32)
        assert torch.count_nonzero(residual) == 0
        valid = weights > 0
        assert alpha[~valid].sum() == 0
        torch.testing.assert_close(
            alpha[valid].sum(-1), torch.ones(valid.sum()), atol=1e-6, rtol=0
        )
    return True


def check_model_initialization():
    batch = synthetic_batch()
    outputs = {}
    salf_digests, adapter_digests = set(), set()
    for arm in ("E0", "A0", "S1", "E2", "E3"):
        configured_seed(666, 2)
        model = PS20Model(arm, 666).eval()
        salf_digests.add(state_digest(model.salf))
        adapter_digests.add(adapter_fine_digest(model))
        with torch.no_grad():
            outputs[arm] = model(batch)[0]
    assert len(salf_digests) == len(adapter_digests) == 1
    for arm in ("E0", "S1", "E2", "E3"):
        torch.testing.assert_close(outputs[arm], outputs["A0"], atol=1e-6, rtol=1e-6)
    return True


def check_loss_paths():
    configured_seed(666, 2)
    model = PS20Model("E3", 666)
    batch = synthetic_batch()
    final, outputs = model(batch)
    coefficients = {
        "main20": 1.0,
        "main160": 0.0,
        "coarse160_aux": 0.5,
        "boundary": 0.1,
        "consistency": 0.05,
    }
    loss, parts = training_loss(final, outputs, batch, "cpu", coefficients)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(np.isfinite(value) for value in parts.values())
    assert model.multiscale.output.weight.grad is not None
    assert model.multiscale.output.weight.grad.abs().sum() > 0
    return True


def check_pilot_methods():
    configured_seed(666, 2)
    model_a = PilotModel("A", 666).eval()
    configured_seed(666, 2)
    model_b = PilotModel("B", 666).eval()
    batch = synthetic_batch()
    with torch.no_grad():
        final_a, _, alpha, _ = model_a(batch, collect_weights=True)
        final_b, _, attention, _ = model_b(batch, collect_weights=True)
    torch.testing.assert_close(final_a, final_b, atol=1e-6, rtol=1e-6)
    assert alpha.shape == (2, 32, 3)
    assert attention.shape == (2, 3, 4, 32, 5)
    valid = batch["fine_weights"] > 0
    torch.testing.assert_close(
        alpha[valid].sum(-1), torch.ones(valid.sum()), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        attention[0].sum(-1), torch.ones(3, 4, 32), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        attention[1, :, :, :24].sum(-1),
        torch.ones(3, 4, 24),
        atol=1e-6,
        rtol=0,
    )
    return True


def main():
    result = {
        "fusion_math": check_fusion_math(),
        "initial_prediction_equivalence": check_model_initialization(),
        "pilot_a_b_initial_equivalence": check_pilot_methods(),
        "loss_and_zero_init_gradient": check_loss_paths(),
    }
    assert all(result.values())
    print(result)


if __name__ == "__main__":
    main()

