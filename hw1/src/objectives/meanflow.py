"""MeanFlow (Geng et al., 2025) — часть 2, пишет автор решения.

Заметки из замеров research-сессии (DiT на MNIST, 329 запусков):
  * время подавать как t ∈ [0,1] (с ×1000 лосс взрывался 3 → 600–800);
  * LR ≈ в 4 раза меньше, чем у CFM на той же сети;
  * доля r≠t ≈ 0.25; logit-normal для (r, t);
  * адаптивный вес p=0 и логировать |du/dt| (кладите в logs["dudt_rms"]);
  * JVP: torch.func.jvp, касательные (v, 0, 1); attention только через math-SDPA
    (with torch.nn.attention.sdpa_kernel(SDPBackend.MATH)); шаг ≈ ×1.8 к CFM.
"""
from __future__ import annotations


class MeanFlow:
    def __init__(self, cfg):
        self.cfg = cfg

    def loss(self, model, x, y, aug=None):
        raise NotImplementedError

    def sample(self, model, n, shape, device, y=None):
        raise NotImplementedError
