"""Adaptive fusion on the frozen native20 storage grid."""
import torch
from torch import nn
from cnn_ps.wavlm_backend import ProjectedCNN
from cnn_ps.train_dual import forward_batch
from cnn_ps.train_wavlm_multilayer import model_config, make_adapter, ARMS
from cnn_ps.wavlm_multilayer import LayerFusionCNN

BASE = "fusion6_9_12"


class AdaptiveCNN(ProjectedCNN):
    def __init__(self, arm, seed):
        super().__init__(model_config(), "wavlm_frozen", seed)
        if arm not in ("G1", "G2"):
            raise ValueError(arm)
        self.scope = arm
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 972)
            self.controller = nn.Sequential(nn.Linear(2304, 128), nn.GELU(), nn.Linear(128, 3))
            nn.init.zeros_(self.controller[-1].weight)
            nn.init.zeros_(self.controller[-1].bias)

    def fuse(self, features, widths, lengths):
        x = features.squeeze(1)
        if x.ndim != 3 or x.shape[:2] != widths.shape or x.shape[-1] != 2304:
            raise ValueError("Expected [B,1,T,2304] features and [B,T] duration weights")
        storage = torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
        valid = (widths > 0) & storage
        clean = torch.where(valid.unsqueeze(-1), x, 0.)
        if self.scope == "G1":
            w = torch.where(valid, widths, 0.).unsqueeze(-1)
            controller_input = (clean * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1e-12)
        else:
            controller_input = clean
        mix = self.controller(controller_input).softmax(-1)
        gates = torch.where(valid.unsqueeze(-1), mix, 0.)
        # A0 includes finite cached tail states in storage-grid coarse pooling.
        storage_mix = torch.where(valid.unsqueeze(-1), gates, 1. / 3.)
        states = torch.where(storage.unsqueeze(-1), x, 0.).unflatten(-1, (3, 768))
        return (states * storage_mix.unsqueeze(-1)).sum(-2), gates


def modules(arm, seed):
    model = (LayerFusionCNN(model_config(), BASE, seed) if arm == "G0" else AdaptiveCNN(arm, seed))
    return model.cuda(), make_adapter(ARMS[BASE], seed, "cuda")


def forward(model, adapter, batch):
    if isinstance(model, AdaptiveCNN):
        fused, gates = model.fuse(batch["features"].cuda(), batch["fine_weights"].cuda(), batch["lengths"])
        inputs = dict(batch, features=fused.unsqueeze(1))
    else:
        inputs = batch
        gates = (batch["fine_weights"].cuda() > 0).unsqueeze(-1) * model.layer_weights()
    scores, outputs = forward_batch(model, adapter, inputs, "cuda")
    return scores, outputs, gates
