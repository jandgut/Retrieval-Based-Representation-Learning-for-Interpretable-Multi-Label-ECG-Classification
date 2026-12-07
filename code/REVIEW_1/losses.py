"""Multi-label contrastive losses.

graded   original MultiLabelSupConLossWeighted: w_ij = J_ij^p for J_ij >= min_jacc            (full model)
uniform  same eligible pairs (J_ij >= min_jacc), every positive weighted 1                    (B1)
exact    positives only when the label sets are identical (J_ij = 1), weight 1               (B2)

Everything except the weight function (temperature, denominators, anchor eligibility, averaging)
is identical to the original implementation in train_embedder_supcon.py.
Note: the original class cannot express "uniform" via p=0 because 0**0 == 1 would make every pair a positive.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from train_embedder_supcon import MultiLabelSupConLossWeighted, RecordSupConLoss  # noqa: F401


class JaccardSupConVariant(nn.Module):
    def __init__(self, mode: str, temperature: float = 0.1, min_jacc: float = 0.10):
        super().__init__()
        if mode not in ("uniform", "exact"):
            raise ValueError(mode)
        self.mode = mode
        self.temperature = float(temperature)
        self.min_jacc = float(min_jacc)

    def forward(self, z: torch.Tensor, y: torch.Tensor, return_stats: bool = False):
        device = z.device
        b = z.shape[0]
        sim = (z @ z.t()) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        y = y.float()
        anchor_ok = y.sum(dim=1) > 0
        inter = y @ y.t()
        y_sum = y.sum(dim=1, keepdim=True)
        union = (y_sum + y_sum.t() - inter).clamp_min(1e-6)
        jacc = inter / union
        eye = torch.eye(b, dtype=torch.bool, device=device)
        if self.mode == "uniform":
            w = (jacc >= self.min_jacc).float()
        else:
            w = (jacc >= 1.0 - 1e-6).float()
        w = w.masked_fill(eye, 0.0)

        exp_sim = torch.exp(sim) * (~eye).float()
        denom = exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12)
        log_prob = sim - torch.log(denom)
        w_sum = w.sum(dim=1)
        valid = (w_sum > 0) & anchor_ok
        if valid.sum() == 0:
            loss = torch.zeros((), device=device, dtype=z.dtype)
        else:
            loss = (-(log_prob * w).sum(dim=1) / w_sum.clamp_min(1e-12))[valid].mean()
        if not return_stats:
            return loss
        avg_pos = w_sum.mean()
        pct_no_pos = ((anchor_ok & ~(w_sum > 0)).float().sum() / anchor_ok.float().sum().clamp_min(1.0))
        avg_jacc_pos = (jacc * (w > 0).float()).sum() / (w > 0).float().sum().clamp_min(1.0)
        return loss, avg_pos, pct_no_pos, avg_jacc_pos


def build_loss(mode: str, temperature: float, pos_p: float, min_jacc: float) -> nn.Module:
    if mode == "graded":
        return MultiLabelSupConLossWeighted(temperature=temperature, ignore_index=None, p=pos_p, min_jacc=min_jacc)
    return JaccardSupConVariant(mode, temperature=temperature, min_jacc=min_jacc)
