"""Two matched pilot treatments over the fixed SALF/CNN-BiGRU backbone."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from cnn_ps.train_wavlm_multilayer import ARMS as LEGACY_ARMS, make_adapter
from cnn_ps.wavlm_backend import ProjectedCNN


SCALE_FACTORS = (2, 4, 8)


class ScaleFeatures(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.norm20 = nn.LayerNorm(256)
        self.projections = nn.ModuleList(
            nn.Linear(256, width) for _ in SCALE_FACTORS
        )
        self.scale_norms = nn.ModuleList(
            nn.LayerNorm(width) for _ in SCALE_FACTORS
        )

    @staticmethod
    def _pool(features, weights, factor):
        batch, time, dim = features.shape
        grouped = features.reshape(batch, time // factor, factor, dim)
        grouped_weights = weights.reshape(batch, time // factor, factor)
        valid = grouped_weights > 0
        safe = torch.where(valid[..., None], grouped, torch.zeros_like(grouped))
        denominator = valid.sum(-1).clamp_min(1)
        pooled = (safe * valid[..., None]).sum(-2) / denominator[..., None]
        valid_token = valid.any(-1)
        expanded = pooled.repeat_interleave(factor, dim=1)
        return expanded, pooled, valid_token

    def forward(self, features, weights, lengths):
        batch, time, _ = features.shape
        if time % 8 or weights.shape != (batch, time):
            raise ValueError("Expected storage grid divisible by eight")
        valid = (
            (weights > 0)
            & (
                torch.arange(time, device=features.device)[None, :]
                < lengths.to(features.device)[:, None]
            )
        )
        clean = torch.where(valid[..., None], features.float(), torch.zeros_like(features))
        weights = weights.float().detach()
        mapped, tokens, token_masks = [], [], []
        for projection, norm, factor in zip(
            self.projections, self.scale_norms, SCALE_FACTORS
        ):
            expanded, pooled, token_mask = self._pool(clean, weights, factor)
            token = norm(projection(pooled)) * token_mask[..., None]
            mapped.append(token.repeat_interleave(factor, dim=1) * valid[..., None])
            tokens.append(token)
            token_masks.append(token_mask)
        return self.norm20(clean), mapped, tokens, token_masks, valid, clean


class DynamicScaleWeighting(nn.Module):
    def __init__(self, width=64, hidden=96):
        super().__init__()
        self.scale_features = ScaleFeatures(width)
        self.controller = nn.Sequential(
            nn.LayerNorm(256 + 3 * width),
            nn.Linear(256 + 3 * width, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.controller[-1].weight)
        nn.init.zeros_(self.controller[-1].bias)
        self.output = nn.Linear(width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, weights, lengths):
        normalized, mapped, _, _, valid, _ = self.scale_features(
            features, weights, lengths
        )
        controller_input = torch.cat([normalized, *mapped], dim=-1)
        alpha = self.controller(controller_input).softmax(-1)
        alpha = torch.where(valid[..., None], alpha, torch.zeros_like(alpha))
        stack = torch.stack(mapped, dim=2)
        fused = (alpha[..., None] * stack).sum(2)
        return self.output(fused).squeeze(-1) * valid, alpha


class LocalScaleCrossAttention(nn.Module):
    """Shared 20ms queries against independent 40/80/160ms key/value tokens."""

    def __init__(self, width=64, heads=4, radius=2, temporal_bias=False):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.scale_features = ScaleFeatures(width)
        self.width, self.heads, self.radius = width, heads, radius
        self.temporal_bias = bool(temporal_bias)
        self.query = nn.Linear(256, width)
        self.keys = nn.ModuleList(nn.Linear(width, width) for _ in SCALE_FACTORS)
        self.values = nn.ModuleList(nn.Linear(width, width) for _ in SCALE_FACTORS)
        self.outputs = nn.ModuleList(nn.Linear(width, width) for _ in SCALE_FACTORS)
        self.combine = nn.Sequential(
            nn.LayerNorm(3 * width),
            nn.Linear(3 * width, width),
            nn.GELU(),
        )
        self.residual = nn.Linear(width, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        if self.temporal_bias:
            # Zero initialization preserves B0 exactly and consumes no RNG samples.
            self.relative_bias = nn.ParameterList(
                nn.Parameter(torch.zeros(heads, (2 * radius + 1) * factor))
                for factor in SCALE_FACTORS
            )
        else:
            self.register_parameter("relative_bias", None)

    @staticmethod
    def relative_indices(time, factor, radius, device=None):
        """Map each query phase and local token offset to the CS-RPB table."""
        offsets = torch.arange(-radius, radius + 1, device=device)
        phase = torch.arange(time, device=device) % factor
        return (offsets[None, :] + radius) * factor + factor - 1 - phase[:, None]

    def forward(self, features, weights, lengths):
        normalized, _, tokens, token_masks, valid, _ = self.scale_features(
            features, weights, lengths
        )
        batch, time, _ = normalized.shape
        head_dim = self.width // self.heads
        query = self.query(normalized).reshape(batch, time, self.heads, head_dim)
        outputs, attention_maps, allowed_maps = [], [], []
        offsets = torch.arange(
            -self.radius, self.radius + 1, device=normalized.device
        )
        for index, (key, value, output, token, token_mask, factor) in enumerate(
            zip(
                self.keys,
                self.values,
                self.outputs,
                tokens,
                token_masks,
                SCALE_FACTORS,
            )
        ):
            count = token.shape[1]
            center = torch.arange(time, device=normalized.device) // factor
            indices = center[:, None] + offsets[None, :]
            in_bounds = (indices >= 0) & (indices < count)
            gathered_indices = indices.clamp(0, count - 1)
            allowed = (
                in_bounds
                & token_mask[:, gathered_indices]
                & valid[:, :, None]
            )
            key_states = key(token).reshape(batch, count, self.heads, head_dim)
            value_states = value(token).reshape(batch, count, self.heads, head_dim)
            gathered_keys = key_states[:, gathered_indices]
            gathered_values = value_states[:, gathered_indices]
            scores = torch.einsum("bthd,btkhd->bhtk", query, gathered_keys)
            scores = scores / math.sqrt(head_dim)
            if self.temporal_bias:
                relative_index = self.relative_indices(
                    time, factor, self.radius, normalized.device
                )
                position_bias = self.relative_bias[index][:, relative_index]
                scores = scores + position_bias.unsqueeze(0).to(scores.dtype)
            masked = scores.masked_fill(~allowed[:, None, :, :], -torch.inf)
            safe = torch.where(
                allowed.any(-1)[:, None, :, None],
                masked,
                torch.zeros_like(masked),
            )
            attention = torch.softmax(safe, dim=-1)
            attention = attention * allowed[:, None, :, :].to(attention.dtype)
            context = torch.einsum("bhtk,btkhd->bthd", attention, gathered_values)
            context = context.reshape(batch, time, self.width)
            outputs.append(output(context) * valid[..., None])
            attention_maps.append(attention)
            allowed_maps.append(allowed)
        combined = self.combine(torch.cat(outputs, dim=-1))
        residual = self.residual(combined).squeeze(-1) * valid
        self.last_allowed = torch.stack(allowed_maps, dim=1).detach()
        return residual, torch.stack(attention_maps, dim=1)


class PilotModel(nn.Module):
    def __init__(
        self,
        method,
        seed,
        width=64,
        heads=4,
        radius=2,
        temporal_bias=None,
    ):
        super().__init__()
        if method not in ("A", "B", "B0", "B1"):
            raise ValueError(method)
        from salf.model import AdaptiveCNN

        self.method = method
        base_method = "A" if method == "A" else "B"
        if temporal_bias is None:
            temporal_bias = method == "B1"
        elif method in ("B0", "B1"):
            if temporal_bias != (method == "B1"):
                raise ValueError("B0/B1 temporal_bias does not match method")
        self.salf = AdaptiveCNN("G2", seed)
        options = dict(LEGACY_ARMS["fusion6_9_12"])
        self.adapter = make_adapter(options, seed, "cpu")
        self.adapter_options = options
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 3100)
            self.multi = (
                DynamicScaleWeighting(width)
                if base_method == "A"
                else LocalScaleCrossAttention(
                    width,
                    heads,
                    radius,
                    temporal_bias=temporal_bias,
                )
            )

    def forward(self, batch, collect_weights=False, return_context=False):
        device = next(self.salf.parameters()).device
        features = batch["features"].to(device)
        weights = batch["fine_weights"].to(device)
        lengths = batch["lengths"].to(device)
        fused, layer_weights = self.salf.fuse(features, weights, lengths)
        native, context = ProjectedCNN.forward(
            self.salf, fused.unsqueeze(1), lengths, return_features=True
        )
        outputs, corrected = [], []
        for index, length in enumerate(lengths.tolist()):
            result = self.adapter(
                context[index, :length],
                native[index, :length],
                weights[index, :length],
            )
            outputs.append(result)
            corrected.append(
                F.pad(result["fine_logits"], (0, native.shape[1] - length))
            )
        final = torch.stack(corrected)
        residual, auxiliary_weights = self.multi(context, weights, lengths)
        final = final + residual
        if collect_weights:
            return final, outputs, auxiliary_weights, layer_weights
        if return_context:
            return final, outputs, context
        return final, outputs


def parameter_breakdown(model):
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "salf_and_backbone": sum(parameter.numel() for parameter in model.salf.parameters()),
        "adapter": sum(parameter.numel() for parameter in model.adapter.parameters()),
        "multi_scale": sum(parameter.numel() for parameter in model.multi.parameters()),
    }

