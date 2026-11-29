"""VAE-латенты для части 2 — пишет автор решения.

train.py вызывает (копии с аугментациями собирает инфраструктура, common/data.build_latent_copies):
    encode(x, device) -> латенты   # x: float [b,3,H,W] в [-1,1] → float [b,4,H/8,W/8]
    decode(z, device) -> картинки  # z: [n,4,h,w] → float [n,3,H,W] в [-1,1] (для сеток сэмплов)
Не забыть vae.config.scaling_factor (0.18215) при encode и обратно при decode.
"""
from __future__ import annotations


def encode(x, device):
    raise NotImplementedError


def decode(z, device):
    raise NotImplementedError
