# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
from __future__ import annotations


def build_model(cfg):
    if cfg.model == "baseline_unet":
        from .baseline_unet import BaselineUNet
        return BaselineUNet(cfg)
    if cfg.model == "mine":
        from .mine import MyModel
        return MyModel(cfg)
    raise ValueError(f"неизвестная модель {cfg.model!r}")
