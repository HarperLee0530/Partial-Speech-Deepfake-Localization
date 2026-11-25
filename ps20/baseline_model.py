"""Feature-only baselines with no A/B temporal multi-scale module."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from cnn_ps.train_wavlm_multilayer import make_adapter, model_config
from cnn_ps.wavlm_backend import ProjectedCNN
from cnn_ps.wavlm_multilayer import LayerFusionCNN


OPTIONS = dict(
    variant="residual",
    normalize_mode="layernorm",
    learned_pool=False,
    boundary_head=True,
    relative_position=False,
    reliability_gate=False,
)


class PureBaselineModel(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        if arm == "M":
            self.backbone = ProjectedCNN(model_config(), "mel_control", seed)
        elif arm == "W0":
            self.backbone = LayerFusionCNN(model_config(), "fusion6_9_12", seed)
        elif arm == "G2":
            from salf.model import AdaptiveCNN
            self.backbone = AdaptiveCNN("G2", seed)
        else:
            raise ValueError(arm)
        self.arm = arm
        self.adapter = make_adapter(OPTIONS, seed, "cpu")

    def forward(self, batch, collect_global_weights=False):
        device = next(self.backbone.parameters()).device
        if self.arm == "G2":
            fused, _ = self.backbone.fuse(
                batch["features"].to(device),
                batch["fine_weights"].to(device),
                batch["lengths"],
            )
            native, context = ProjectedCNN.forward(
                self.backbone, fused.unsqueeze(1), batch["lengths"],
                return_features=True,
            )
        else:
            native, context = self.backbone(
                batch["features"].to(device),
                batch["lengths"],
                return_features=True,
            )
        outputs, corrected = [], []
        for index, length in enumerate(batch["lengths"].tolist()):
            result = self.adapter(
                context[index, :length],
                native[index, :length],
                batch["fine_weights"][index, :length].to(device),
            )
            outputs.append(result)
            corrected.append(
                F.pad(result["fine_logits"], (0, native.shape[1] - length))
            )
        final = torch.stack(corrected)
        if collect_global_weights:
            weights = self.backbone.layer_weights() if self.arm == "W0" else None
            return final, outputs, weights
        return final, outputs


def parameter_breakdown(model):
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "backbone": sum(parameter.numel() for parameter in model.backbone.parameters()),
        "adapter": sum(parameter.numel() for parameter in model.adapter.parameters()),
    }

