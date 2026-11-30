# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Цели обучения. Контракт объекта цели:

    obj = build_objective(cfg)
    loss, logs = obj.loss(model, x, y, aug)   # x — батч ([-1,1] пиксели или латенты), y — классы или None,
                                              # aug — [B, AUG_DIM] параметры аугментации или None (чистые)
                                              # → передать в model(..., y=y, aug=aug)
                                              # logs: dict[str, float|Tensor] → metrics.jsonl
                                              # случайность — из глобального RNG torch (для детерминированного val)
    x = obj.sample(model, n, shape, device, y=None)   # @torch.no_grad; aug при генерации = None (чистые)
"""
from __future__ import annotations


def build_objective(cfg):
    if cfg.objective == "ddpm":
        from .ddpm import DDPM
        return DDPM(cfg)
    if cfg.objective == "meanflow":
        from .meanflow import MeanFlow
        return MeanFlow(cfg)
    if cfg.objective == "_smoke":       # только для проверки инфраструктуры
        from ._smoke import Smoke
        return Smoke(cfg)
    raise ValueError(f"неизвестная цель {cfg.objective!r}")
