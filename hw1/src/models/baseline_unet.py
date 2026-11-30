# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Базовый вариант R: UNet на ResNet-блоках из diffusers (то, что предполагает ТЗ).

Обёртка приводит его к общему контракту моделей:
    model(x, t, r=None, y=None, aug=None) -> тензор той же формы
t ∈ [0, 1] (внутри UNet2DModel получает t·1000, как в DDPM); r не используется.
Условия (класс и вектор аугментации) суммируются в один эмбеддинг и подаются через
class_embed_type="identity" (складывается с эмбеддингом времени внутри UNet).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from diffusers import UNet2DModel

from common.augment import AUG_DIM


def _arch(cfg) -> dict:
    c, h, _ = cfg.data_shape
    if cfg.space == "latent":            # 4×32×32
        blocks = (128, 256, 512)
        down = ("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D")
        up = ("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D")
    elif h <= 32:                        # DEBUG: 3×32×32
        blocks = (64, 128, 128)
        down = ("DownBlock2D", "AttnDownBlock2D", "DownBlock2D")
        up = ("UpBlock2D", "AttnUpBlock2D", "UpBlock2D")
    else:                                # 3×64×64 (и 128)
        blocks = (128, 128, 256, 256)
        down = ("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D")
        up = ("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D")
    kw = dict(sample_size=h, in_channels=c, out_channels=c, layers_per_block=2,
              block_out_channels=blocks, down_block_types=down, up_block_types=up)
    if cfg.debug:
        kw["layers_per_block"] = 1
    if cfg.class_cond or cfg.aug:
        kw["class_embed_type"] = "identity"
    kw.update(cfg.model_kwargs)
    return kw


class BaselineUNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        kw = _arch(cfg)
        self.unet = UNet2DModel(**kw)
        temb = kw["block_out_channels"][0] * 4
        self.cls = nn.Embedding(cfg.num_classes + 1, temb) if cfg.class_cond else None  # +1: «пустой» для CFG
        self.aug = nn.Linear(AUG_DIM, temb) if cfg.aug else None
        if self.aug is not None:
            nn.init.zeros_(self.aug.weight)   # на старте условие на aug = 0 → не мешает
            nn.init.zeros_(self.aug.bias)

    def forward(self, x, t, r=None, y=None, aug=None):
        emb = None
        if self.cls is not None:
            y = y if y is not None else torch.full((x.shape[0],), self.cls.num_embeddings - 1,
                                                   device=x.device, dtype=torch.long)
            emb = self.cls(y)
        if self.aug is not None:
            a = aug if aug is not None else torch.zeros(x.shape[0], AUG_DIM, device=x.device)
            e = self.aug(a.to(self.aug.weight.dtype))
            emb = e if emb is None else emb + e
        return self.unet(x, t * 1000, class_labels=emb).sample
