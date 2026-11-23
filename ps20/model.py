"""Fixed SALF G2 backbone with optional four-resolution temporal fusion."""
from __future__ import annotations

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from cnn_ps.train_wavlm_multilayer import ARMS as LEGACY_ARMS, make_adapter
from cnn_ps.wavlm_backend import ProjectedCNN


SCALES_MS = (40, 80, 160)
SCALE_FACTORS = (2, 4, 8)


class FourResolutionFusion(nn.Module):
    """Fuse pooled 40/80/160ms contexts back on the native 20ms timeline.

    mode='global' learns one softmax distribution shared by all positions.
    mode='dynamic' learns one softmax distribution per valid 20ms position.
    The output residual is zero initialized, so adding this module initially
    preserves the fine-branch logits exactly.
    """

    def __init__(self, width=64, hidden=96, mode="dynamic"):
        super().__init__()
        if mode not in ("global", "dynamic"):
            raise ValueError(mode)
        self.mode = mode
        self.width = int(width)
        self.projections = nn.ModuleList(
            nn.Linear(256, self.width) for _ in SCALE_FACTORS
        )
        self.fine_norm = nn.LayerNorm(256)
        self.scale_norms = nn.ModuleList(
            nn.LayerNorm(self.width) for _ in SCALE_FACTORS
        )
        self.global_logits = nn.Parameter(torch.zeros(len(SCALE_FACTORS)))
        self.dynamic = nn.Sequential(
            nn.LayerNorm(256 + self.width * len(SCALE_FACTORS)),
            nn.Linear(256 + self.width * len(SCALE_FACTORS), hidden),
            nn.GELU(),
            nn.Linear(hidden, len(SCALE_FACTORS)),
        )
        nn.init.zeros_(self.dynamic[-1].weight)
        nn.init.zeros_(self.dynamic[-1].bias)
        self.output = nn.Linear(self.width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _pool_scale(features, weights, factor):
        batch, time, dim = features.shape
        if time % 8 or weights.shape != (batch, time):
            raise ValueError("Storage grid must be divisible by eight")
        grouped = features.reshape(batch, time // factor, factor, dim)
        grouped_weights = weights.reshape(batch, time // factor, factor)
        valid = grouped_weights > 0
        safe = torch.where(valid[..., None], grouped, torch.zeros_like(grouped))
        denominator = valid.sum(-1).clamp_min(1)
        pooled = (safe * valid[..., None]).sum(-2) / denominator[..., None]
        expanded = pooled.repeat_interleave(factor, dim=1) * (weights > 0)[..., None]
        return expanded, valid.any(-1)

    def forward(self, features, weights, lengths):
        features = features.float()
        weights = weights.float().detach()
        valid = (
            (weights > 0)
            & (
                torch.arange(features.shape[1], device=features.device)[None, :]
                < lengths.to(features.device)[:, None]
            )
        )
        clean = torch.where(valid[..., None], features, torch.zeros_like(features))
        scale_features = []
        for projection, norm, factor in zip(
            self.projections, self.scale_norms, SCALE_FACTORS
        ):
            pooled, _ = self._pool_scale(clean, weights, factor)
            scale_features.append(norm(projection(pooled)) * valid[..., None])
        scale_stack = torch.stack(scale_features, dim=2)
        if self.mode == "global":
            alpha = self.global_logits.softmax(0)
            alpha = alpha[None, None, :].expand(
                features.shape[0], features.shape[1], len(SCALE_FACTORS)
            )
        else:
            dynamic_input = torch.cat(
                [self.fine_norm(clean), *scale_features], dim=-1
            )
            alpha = self.dynamic(dynamic_input).softmax(-1)
        alpha = torch.where(valid[..., None], alpha, torch.zeros_like(alpha))
        fused = (alpha[..., None] * scale_stack).sum(2)
        residual = self.output(fused).squeeze(-1) * valid
        return residual, alpha


class PS20Model(nn.Module):
    """The unchanged SALF G2 layer fusion followed by CNN-BiGRU."""

    def __init__(self, arm, seed):
        super().__init__()
        if arm not in ("E0", "A0", "S1", "E2", "E3"):
            raise ValueError(arm)
        # Import lazily so tests can report a dependency error before CUDA setup.
        from salf.model import AdaptiveCNN

        self.arm = arm
        self.salf = AdaptiveCNN("G2", seed)
        options = dict(LEGACY_ARMS["fusion6_9_12"])
        if arm == "E0":
            options.update(variant="residual", learned_pool=False)
        self.adapter = make_adapter(options, seed, "cpu")
        self.adapter_options = options
        self.multiscale = None
        if arm in ("E2", "E3"):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 2040)
                self.multiscale = FourResolutionFusion(
                    mode="global" if arm == "E2" else "dynamic"
                )

    def forward(self, batch, collect_weights=False):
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
            branch_logits = (
                result["fine_logits"]
                if self.arm in ("E0", "E2", "E3")
                else result["final_logits"]
            )
            corrected.append(
                F.pad(branch_logits, (0, native.shape[1] - length))
            )
        final = torch.stack(corrected)
        alpha = None
        if self.multiscale is not None:
            residual, alpha = self.multiscale(context, weights, lengths)
            final = final + residual
        if collect_weights:
            return final, outputs, alpha, layer_weights
        return final, outputs


def model_partition(arm):
    return {
        "shared_salf_g2": True,
        "fine_adapter": True,
        "coarse_adapter": arm != "E0",
        "four_resolution": arm in ("E2", "E3"),
        "scale_weighting": {
            "E2": "global_softmax",
            "E3": "per_20ms_mlp_softmax",
        }.get(arm),
    }


def adapter_fine_digest(model):
    """Hash parameters shared by the fine branch of every experiment."""
    digest = hashlib.sha256()
    prefixes = (
        "adapter.feature_norm.",
        "adapter.fine_projection.",
        "adapter.fine_output.",
        "adapter.boundary_output.",
    )
    for name, tensor in sorted(model.state_dict().items()):
        if not name.startswith(prefixes):
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_model(arm, seed, checkpoint, device):
    model = PS20Model(arm, seed)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device)


def check_initial_equivalence(seed, batch, device):
    """E2 and E3 must initially reproduce the shared base/fine prediction."""
    models = {}
    outputs = {}
    for arm in ("A0", "E2", "E3"):
        torch.manual_seed(seed)
        models[arm] = PS20Model(arm, seed).to(device).eval()
        with torch.inference_mode():
            final, adapter_outputs = models[arm](batch)
            outputs[arm] = final
    torch.testing.assert_close(outputs["E2"], outputs["A0"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(outputs["E3"], outputs["A0"], rtol=1e-6, atol=1e-6)
    return True


def scale_mass(alpha, valid):
    if alpha is None:
        raise ValueError("Scale weights are unavailable")
    if alpha.shape[-1] != 3:
        raise ValueError("Expected three scale weights")
    masked = alpha[valid]
    if not torch.isfinite(masked).all():
        raise ValueError("Nonfinite scale weights")
    if not torch.allclose(masked.sum(-1), torch.ones_like(masked[:, 0]), atol=1e-6):
        raise ValueError("Scale weights do not sum to one")
    return masked

