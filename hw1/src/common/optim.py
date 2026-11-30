# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Сборка оптимизаторов по ролям параметров (muP) + LR-schedule.

Контракт с моделью (её пишет автор решения):
    model.param_roles() -> {имя_параметра: "input" | "hidden" | "output" | "vector"}
    model.width, model.base_width  (m = width / base_width)
Модель сама отвечает за muP-инициализацию (zero-init выхода, adaLN-zero и т.п.).

Правила (m = width / base_width):
    роль    | AdamW-режим LR | Muon-режим
    input   | η              | AdamW, η
    hidden  | η / m          | Muon, η_muon (adjust_lr_fn: spectral_unclamped = √(fan_out/fan_in))
    output  | η / m          | AdamW, η / m
    vector  | η              | AdamW, η
Без cfg.mup (базовый вариант R) — обычный AdamW с единым LR на всё.
"""
from __future__ import annotations

import math

import torch


def _roles(model) -> dict[str, str]:
    if not hasattr(model, "param_roles"):
        raise AttributeError("cfg.mup=True, но модель не реализует param_roles()")
    roles = model.param_roles()
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    missing, extra = names - roles.keys(), roles.keys() - names
    if missing or extra:
        raise ValueError(f"param_roles не совпадает с параметрами: нет {sorted(missing)[:5]}, "
                         f"лишние {sorted(extra)[:5]}")
    bad = {n: r for n, r in roles.items() if r not in ("input", "hidden", "output", "vector")}
    if bad:
        raise ValueError(f"неизвестные роли: {bad}")
    return roles


def build_optimizers(cfg, model) -> list[torch.optim.Optimizer]:
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    adam_kw = dict(betas=tuple(cfg.betas), weight_decay=cfg.weight_decay)

    if not cfg.mup:
        if cfg.optimizer != "adamw":
            raise ValueError("Muon используется только вместе с muP-ролями (cfg.mup=True)")
        return [torch.optim.AdamW(params.values(), lr=cfg.lr, **adam_kw)]

    roles = _roles(model)
    m = model.width / model.base_width
    by_role = {r: [params[n] for n in params if roles[n] == r]
               for r in ("input", "hidden", "output", "vector")}

    if cfg.optimizer == "adamw":
        groups = [
            {"params": by_role["input"] + by_role["vector"], "lr": cfg.lr, "role": "in/vec"},
            {"params": by_role["hidden"], "lr": cfg.lr / m, "role": "hidden"},
            {"params": by_role["output"], "lr": cfg.lr / m, "role": "output"},
        ]
        return [torch.optim.AdamW([g for g in groups if g["params"]], **adam_kw)]

    if cfg.optimizer == "muon":
        not2d = [n for n in params if roles[n] == "hidden" and params[n].ndim != 2]
        if not2d:
            raise ValueError(f"Muon принимает только 2D-матрицы; hidden не-2D: {not2d[:5]}")
        muon_lr = cfg.extra.get("muon_lr", cfg.lr)
        adam_lr = cfg.extra.get("adam_lr", cfg.lr)
        muon = torch.optim.Muon(by_role["hidden"], lr=muon_lr,
                                weight_decay=cfg.extra.get("muon_wd", 0.0),
                                adjust_lr_fn=cfg.muon_adjust_lr)
        adam = torch.optim.AdamW([
            {"params": by_role["input"] + by_role["vector"], "lr": adam_lr, "role": "in/vec"},
            {"params": by_role["output"], "lr": adam_lr / m, "role": "output"},
        ], **adam_kw)
        return [muon, adam]

    raise ValueError(f"неизвестный optimizer {cfg.optimizer!r}")


class LRSchedule:
    """Линейный warmup, затем constant или cosine. Множитель применяется ко всем группам."""

    def __init__(self, cfg, opts: list[torch.optim.Optimizer]):
        self.cfg = cfg
        self.opts = opts
        self.base = [[g["lr"] for g in o.param_groups] for o in opts]

    def factor(self, step: int) -> float:
        c = self.cfg
        if step < c.warmup_steps:
            return (step + 1) / c.warmup_steps
        if c.lr_schedule == "cosine":
            p = (step - c.warmup_steps) / max(1, c.steps - c.warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
        return 1.0

    def step(self, step: int) -> float:
        f = self.factor(step)
        for o, bl in zip(self.opts, self.base):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * f
        return f
