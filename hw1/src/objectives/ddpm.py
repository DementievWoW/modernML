"""DDPM (ε-pred) — часть 1, пишет автор решения.

Что должно быть (см. контракт в objectives/__init__.py):
  * loss: зашумление x_t по расписанию, предсказание ε, MSE (+ min-SNR-γ взвешивание);
    модели передаётся t ∈ [0,1] (timestep / T).
  * sample: обратный процесс (можно через diffusers DDPMScheduler — тогда он же пригодится в части 3).
"""
from __future__ import annotations


class DDPM:
    def __init__(self, cfg):
        self.cfg = cfg

    def loss(self, model, x, y, aug=None):
        raise NotImplementedError

    def sample(self, model, n, shape, device, y=None):
        raise NotImplementedError
