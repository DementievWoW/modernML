# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Фиктивная цель ТОЛЬКО для проверки инфраструктуры (не диффузия): модель учится
восстанавливать вход. Нужна, чтобы прогнать train.py до того, как готовы ddpm/meanflow."""
from __future__ import annotations

import torch
import torch.nn.functional as F


class Smoke:
    def __init__(self, cfg):
        self.cfg = cfg

    def loss(self, model, x, y, aug=None):
        t = torch.rand(x.shape[0], device=x.device)
        out = model(x, t, y=y, aug=aug)
        return F.mse_loss(out, x), {}

    @torch.no_grad()
    def sample(self, model, n, shape, device, y=None):
        x = torch.randn(n, *shape, device=device).clamp(-1, 1)
        return model(x, torch.ones(n, device=device), y=y)
