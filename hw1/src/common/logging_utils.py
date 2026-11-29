"""Логирование запуска: metrics.jsonl, сетки картинок, config.json.

Всё пишется в run_dir, поэтому фоновые процессы обучения и ячейка-монитор в
блокноте общаются только через файлы на Drive (см. monitor.py).
"""
from __future__ import annotations

import json
import math
import os
import time

import torch


class MetricsLogger:
    def __init__(self, run_dir: str):
        os.makedirs(run_dir, exist_ok=True)
        self.path = os.path.join(run_dir, "metrics.jsonl")
        self.t0 = time.time()

    def log(self, step: int, **metrics) -> None:
        rec = {"step": step, "time": round(time.time() - self.t0, 2)}
        for k, v in metrics.items():
            if isinstance(v, torch.Tensor):
                v = v.detach().float().item()
            rec[k] = v
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def save_config(cfg, run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2, default=str, ensure_ascii=False)


def save_grid(images: torch.Tensor, path: str, nrow: int | None = None) -> None:
    """images: float [N,3,H,W] в [-1,1] → PNG-сетка."""
    from torchvision.utils import save_image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nrow = nrow or int(math.ceil(math.sqrt(images.shape[0])))
    save_image(images.detach().float().clamp(-1, 1).add(1).div(2), path, nrow=nrow, padding=1)
