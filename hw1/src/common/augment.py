# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Аугментации «без утечки» (non-leaking augmentation, Karras et al., EDM 2022) — на GPU.

Идея: применяем сильные геометрические искажения, но ПЕРЕДАЁМ МОДЕЛИ их параметры
вектором `aug` (AUG_DIM чисел). Модель учит «цветок» и «искажение» раздельно; при
генерации подаём aug = 0 («без искажений») → искажения в сэмплы не протекают.
Каждое преобразование применяется с вероятностью p (у EDM ~0.12–0.15), поэтому
чистые картинки модель тоже видит постоянно.

Цвет (hue) НЕ трогаем: для цветов это признак класса. Горизонтальный flip — естественный,
применяется без метки.

Вектор aug (нули = нет искажения):
  0  log2 изотропного масштаба
  1  sin(угол поворота)
  2  cos(угол поворота) − 1
  3  log2 анизотропного масштаба
  4  сдвиг по x (доля размера)
  5  сдвиг по y
  6  log2 масштаба кропа (zoom-in: <0 → берём меньшую часть исходника)
  7  флаг «аугментация применена» (0/1)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

AUG_DIM = 8


@dataclass
class AugConfig:
    p: float = 0.15                 # вероятность каждого преобразования
    scale_std: float = 0.2          # log2 изотропного масштаба ~ N(0, std)
    rot_max_deg: float = 30.0
    aniso_std: float = 0.2
    translate_std: float = 0.1      # доля размера
    crop_min: float = 0.6           # кроп: доля стороны исходника ∈ [crop_min, 1]
    hflip: bool = True


def _rand_mask(b, p, device, g):
    return (torch.rand(b, device=device, generator=g) < p).float()


def augment(x: torch.Tensor, out_res: int, cfg: AugConfig, g: torch.Generator | None = None,
            enabled: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """x: float [B,C,H,W] в [-1,1] (H ≥ out_res, обычно 2×). → (x_aug [B,C,out,out], aug [B,AUG_DIM])."""
    B, dev = x.shape[0], x.device
    aug = torch.zeros(B, AUG_DIM, device=dev)
    if cfg.hflip:
        flip = torch.rand(B, device=dev, generator=g) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    if not enabled:
        return F.interpolate(x, size=out_res, mode="bilinear", antialias=True,
                             align_corners=False), aug

    def n(std):
        return torch.randn(B, device=dev, generator=g) * std

    m = lambda: _rand_mask(B, cfg.p, dev, g)  # noqa: E731
    s_iso = n(cfg.scale_std) * m()
    ang = (torch.rand(B, device=dev, generator=g) * 2 - 1) * math.radians(cfg.rot_max_deg) * m()
    s_an = n(cfg.aniso_std) * m()
    tmask = m()
    tx, ty = n(cfg.translate_std) * tmask, n(cfg.translate_std) * tmask
    cmask = m()
    crop = (cfg.crop_min + (1 - cfg.crop_min) * torch.rand(B, device=dev, generator=g)) ** cmask
    crop_log = torch.log2(crop)

    # Матрица: выходные координаты → координаты входа (affine_grid работает в [-1,1]).
    # Порядок: кроп (zoom) · поворот · анизотропия · изотропный масштаб, затем сдвиг.
    sx = crop * torch.exp2(-s_iso) * torch.exp2(-s_an / 2)
    sy = crop * torch.exp2(-s_iso) * torch.exp2(s_an / 2)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([cos * sx, -sin * sy, tx * 2], -1),
        torch.stack([sin * sx, cos * sy, ty * 2], -1),
    ], 1)
    # сначала сглаживаем до 2× out_res (если исходник больше), потом сэмплим сеткой
    if x.shape[-1] > 2 * out_res:
        x = F.interpolate(x, size=2 * out_res, mode="bilinear", antialias=True, align_corners=False)
    grid = F.affine_grid(theta, (B, x.shape[1], 2 * out_res, 2 * out_res), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    x = F.interpolate(x, size=out_res, mode="bilinear", antialias=True, align_corners=False)

    applied = ((s_iso != 0) | (ang != 0) | (s_an != 0) | (tmask > 0) | (cmask > 0)).float()
    aug = torch.stack([s_iso, sin, cos - 1, s_an, tx, ty, crop_log, applied], -1)
    return x.clamp(-1, 1), aug
