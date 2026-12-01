"""VAE-латенты для части 2.

train.py вызывает (копии с аугментациями собирает инфраструктура, common/data.build_latent_copies):
    encode(x, device) -> латенты   # x: float [b,3,H,W] в [-1,1] → float [b,4,H/8,W/8]
    decode(z, device) -> картинки  # z: [n,4,h,w] → float [n,3,H,W] в [-1,1] (для сеток сэмплов)

Латенты умножаются на vae.config.scaling_factor (0.18215) при encode и делятся при decode,
так что снаружи их std ≈ 1.

VAE грузится один раз на устройство и кэшируется. Считаем в float32 кусками по CHUNK,
чтобы влезать в 6 ГБ. Результат возвращается на том же устройстве, где лежал вход.
"""
from __future__ import annotations

import os

import torch
from diffusers import AutoencoderKL

VAE_ID = os.environ.get("VAE_ID", "stabilityai/sd-vae-ft-mse")
CHUNK = int(os.environ.get("VAE_CHUNK", 16))
SAMPLE_POSTERIOR = True   # True: z ~ q(z|x) (как в DiT/SiT); False: мода (детерминированно)

_cache: dict[str, AutoencoderKL] = {}


def _vae(device) -> AutoencoderKL:
    key = str(device)
    if key not in _cache:
        vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.float32)
        _cache[key] = vae.to(device).eval().requires_grad_(False)
    return _cache[key]


@torch.no_grad()
def encode(x, device):
    vae = _vae(device)
    scale = vae.config.scaling_factor
    out = []
    for xb in x.split(CHUNK):
        dist = vae.encode(xb.to(device, torch.float32)).latent_dist
        z = dist.sample() if SAMPLE_POSTERIOR else dist.mode()
        out.append((z * scale).to(x.device))
    return torch.cat(out)


@torch.no_grad()
def decode(z, device):
    vae = _vae(device)
    scale = vae.config.scaling_factor
    out = []
    for zb in z.split(CHUNK):
        img = vae.decode(zb.to(device, torch.float32) / scale).sample
        out.append(img.clamp(-1, 1).to(z.device))
    return torch.cat(out)
