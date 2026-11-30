# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Результаты в основном блокноте: загрузка обученных весов, генерация, сетки, проверка на запоминание.

    from common.results import load_run, generate, show_images, nearest_neighbors
    run = load_run("R_pixel")                       # EMA-веса из run_dir (ema_best.pt), модель в eval
    x = generate(run, n=64, seed=0)                 # картинки [n,3,H,W] в [-1,1] (латенты декодируются)
    show_images(x, "R_pixel, DDPM 1000 шагов")
    nearest_neighbors(run, x[:8])                   # сгенерированная → ближайшая из датасета

Все параметры сэмплера (число шагов, генератор и т.п.) передаются в obj.sample как есть:
    generate(run, n=16, num_inference_steps=50)
Для части 3 (другой scheduler) — подменить его у run.obj и вызвать generate снова.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass

import torch

from .config import Config, default_runs_root


@dataclass
class Run:
    name: str
    cfg: Config
    model: torch.nn.Module
    obj: object
    device: torch.device
    weights: str


def _read_config(run_dir: str) -> Config:
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    names = {f.name for f in dataclasses.fields(Config)}
    kw = {k: v for k, v in raw.items() if k in names}      # run_dir/dtype — вычисляемые, не поля
    if "betas" in kw:
        kw["betas"] = tuple(kw["betas"])
    return Config(**kw)


def load_run(name: str, which: str = "ema_best", root: str | None = None,
             device: str | None = None) -> Run:
    """Модель запуска с EMA-весами: which = "ema_best" (лучший val) | "ema_final" | "ckpt" (последний)."""
    from models import build_model
    from objectives import build_objective
    root = root or default_runs_root()
    run_dir = os.path.join(root, name)
    if not os.path.isdir(run_dir):
        have = sorted(d for d in os.listdir(root)) if os.path.isdir(root) else []
        raise FileNotFoundError(f"нет запуска {run_dir}; есть: {have}")
    cfg = _read_config(run_dir).replace(runs_root=root)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    path = os.path.join(run_dir, f"{which}.pt")
    sd = torch.load(path, map_location=dev)
    if which == "ckpt":
        sd = sd["ema"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(sd)
    model.eval().requires_grad_(False)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{name}: {n:.1f}M параметров, веса {path} "
          f"({time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(path)))})")
    return Run(name, cfg, model, build_objective(cfg), dev, path)


@torch.no_grad()
def generate(run: Run, n: int = 64, seed: int = 0, y=None, batch: int = 64, **sample_kwargs) -> torch.Tensor:
    """n картинок [n,3,H,W] в [-1,1] на CPU. Латенты декодируются VAE (latents.decode).

    seed фиксирует глобальный RNG torch на время генерации — одинаковый шум для сравнения
    scheduler'ов и моделей.
    """
    cfg, dev = run.cfg, run.device
    dtype = cfg.dtype if dev.type == "cuda" else torch.float32
    outs = []
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        for i in range(0, n, batch):
            b = min(batch, n - i)
            yb = None if y is None else y[i:i + b].to(dev)
            with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                x = run.obj.sample(run.model, b, cfg.data_shape, dev, y=yb, **sample_kwargs)
            x = x.float()
            if cfg.space == "latent":
                import latents
                x = latents.decode(x, dev).float()
            outs.append(x.clamp(-1, 1).cpu())
    return torch.cat(outs)


def show_images(x: torch.Tensor, title: str = "", nrow: int | None = None, size: float = 8.0):
    """Сетка картинок [n,3,H,W] в [-1,1] через matplotlib (остаётся в выводе блокнота)."""
    import math
    import matplotlib.pyplot as plt
    n, c, h, w = x.shape
    nrow = nrow or int(math.ceil(math.sqrt(n)))
    rows, pad = int(math.ceil(n / nrow)), 2
    grid = torch.ones(c, rows * (h + pad) + pad, nrow * (w + pad) + pad)
    for i in range(n):
        r, col = divmod(i, nrow)
        grid[:, pad + r * (h + pad):pad + r * (h + pad) + h, pad + col * (w + pad):pad + col * (w + pad) + w] = \
            x[i].float().add(1).div(2).clamp(0, 1)
    fig = plt.figure(figsize=(size, size * grid.shape[1] / grid.shape[2]))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()
    return fig


@torch.no_grad()
def nearest_neighbors(run: Run, gen: torch.Tensor, k: int = 3, res: int = 64) -> torch.Tensor:
    """Проверка на запоминание: для каждой сгенерированной картинки — k ближайших из ВСЕГО датасета
    (L2 в пикселях на res×res). Рисует строки «генерация | соседи» и возвращает расстояния [n, k].

    Если генерации почти совпадают с соседями — модель копирует обучающие картинки.
    """
    from .data import load_images
    imgs, _ = load_images(res, run.cfg.use_test_split)          # uint8 [N,3,res,res]
    g = gen.float()
    if g.shape[-1] != res:
        g = torch.nn.functional.interpolate(g, size=res, mode="bilinear", antialias=True, align_corners=False)
    dev = run.device
    gq = g.to(dev).flatten(1)
    best_d = torch.full((g.shape[0], k), float("inf"), device=dev)
    best_i = torch.zeros((g.shape[0], k), dtype=torch.long, device=dev)
    for s in range(0, imgs.shape[0], 1024):                     # по кускам: весь датасет на GPU не нужен
        db = imgs[s:s + 1024].to(dev).float().div(127.5).sub(1).flatten(1)
        d = torch.cdist(gq, db)
        d_all = torch.cat([best_d, d], 1)
        i_all = torch.cat([best_i, torch.arange(s, s + db.shape[0], device=dev).expand(g.shape[0], -1)], 1)
        best_d, j = d_all.topk(k, dim=1, largest=False)
        best_i = i_all.gather(1, j)
    rows = []
    for a in range(g.shape[0]):
        rows.append(g[a])
        rows += [imgs[i].float().div(127.5).sub(1) for i in best_i[a].cpu()]
    rms = (best_d / gq.shape[1] ** 0.5).cpu()                   # RMS-расстояние на пиксель, шкала [-1,1]
    show_images(torch.stack(rows), f"{run.name}: генерация | {k} ближайших из датасета "
                f"(RMS до ближайшего: {rms[:, 0].mean():.3f})", nrow=k + 1, size=2.2 * (k + 1))
    return rms
