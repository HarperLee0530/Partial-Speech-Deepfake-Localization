"""Explicit loss definitions for E0/A0/S1/E2/E3."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from cnn_ps.backbone import pool_logits


def weighted_bce(logits, labels, weights):
    valid = weights > 0
    if not valid.any():
        return logits.sum() * 0
    values = F.binary_cross_entropy_with_logits(
        logits[valid], labels[valid], reduction="none"
    )
    return (values * weights[valid]).sum() / weights[valid].sum()


def boundary_targets(labels, weights):
    target = torch.zeros_like(labels)
    pair = torch.zeros_like(weights)
    target[1:] = (labels[1:] != labels[:-1]).to(labels.dtype)
    pair[1:] = torch.minimum(weights[1:], weights[:-1])
    target = torch.where(pair > 0, target, torch.zeros_like(target))
    return target, pair


def training_loss(final, outputs, batch, device, coefficients):
    required = {"main20", "main160", "coarse160_aux", "boundary", "consistency"}
    if set(coefficients) != required:
        raise ValueError(f"Loss config must contain exactly {sorted(required)}")
    fine_labels = batch["fine_labels"].to(device)
    fine_weights = batch["fine_weights"].to(device)
    coarse_labels = batch["labels"].to(device)
    coarse_weights = batch["weights"].to(device)
    main20 = weighted_bce(final, fine_labels, fine_weights)

    pooled, pooled_lengths = pool_logits(final, batch["lengths"], 0.16)
    if not torch.equal(pooled_lengths, batch["label_lengths"]):
        raise ValueError("Native-to-160ms grid mismatch")
    main160 = weighted_bce(pooled, coarse_labels, coarse_weights)

    coarse_aux = final.new_zeros(())
    if outputs:
        aux_logits, aux_labels, aux_weights = [], [], []
        for index, result in enumerate(outputs):
            count = len(result["coarse_logits"])
            aux_logits.append(result["coarse_logits"])
            aux_labels.append(coarse_labels[index, :count])
            aux_weights.append(coarse_weights[index, :count])
        coarse_aux = weighted_bce(
            torch.cat(aux_logits), torch.cat(aux_labels), torch.cat(aux_weights)
        )

    boundary_logits, boundary_labels, boundary_weights = [], [], []
    same_numerator = final.new_zeros(())
    same_denominator = final.new_zeros(())
    for index, result in enumerate(outputs):
        count = len(result["final_logits"])
        labels = fine_labels[index, :count]
        weights = fine_weights[index, :count]
        target, pair = boundary_targets(labels, weights)
        boundary_logits.append(result["boundary_logits"])
        boundary_labels.append(target)
        boundary_weights.append(pair)
        inside = torch.minimum(weights[1:], weights[:-1]) * (labels[1:] == labels[:-1])
        probability = final[index, :count].sigmoid()
        same_numerator = same_numerator + (
            (probability[1:] - probability[:-1]).square() * inside
        ).sum()
        same_denominator = same_denominator + inside.sum()
    boundary = weighted_bce(
        torch.cat(boundary_logits),
        torch.cat(boundary_labels),
        torch.cat(boundary_weights),
    )
    consistency = same_numerator / same_denominator.clamp_min(1e-8)

    terms = {
        "main20": main20,
        "main160": main160,
        "coarse160_aux": coarse_aux,
        "boundary": boundary,
        "consistency": consistency,
    }
    total = sum(float(coefficients[name]) * value for name, value in terms.items())
    return total, {
        "total": float(total.detach()),
        **{name: float(value.detach()) for name, value in terms.items()},
    }


def training_loss_20_only(final, outputs, batch, device):
    """Native-20ms BCE plus the boundary and consistency terms it defines."""
    fine_labels = batch["fine_labels"].to(device)
    fine_weights = batch["fine_weights"].to(device)
    main20 = weighted_bce(final, fine_labels, fine_weights)
    boundary_logits, boundary_labels, boundary_weights = [], [], []
    same_numerator = final.new_zeros(())
    same_denominator = final.new_zeros(())
    for index, result in enumerate(outputs):
        count = len(result["fine_logits"])
        labels = fine_labels[index, :count]
        weights = fine_weights[index, :count]
        target, pair = boundary_targets(labels, weights)
        boundary_logits.append(result["boundary_logits"])
        boundary_labels.append(target)
        boundary_weights.append(pair)
        inside = torch.minimum(weights[1:], weights[:-1]) * (labels[1:] == labels[:-1])
        probability = final[index, :count].sigmoid()
        same_numerator = same_numerator + (
            (probability[1:] - probability[:-1]).square() * inside
        ).sum()
        same_denominator = same_denominator + inside.sum()
    boundary = weighted_bce(
        torch.cat(boundary_logits),
        torch.cat(boundary_labels),
        torch.cat(boundary_weights),
    )
    consistency = same_numerator / same_denominator.clamp_min(1e-8)
    total = main20 + 0.1 * boundary + 0.05 * consistency
    return total, {
        "total": float(total.detach()),
        "main20": float(main20.detach()),
        "boundary": float(boundary.detach()),
        "consistency": float(consistency.detach()),
    }

