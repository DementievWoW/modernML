# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Данные: Oxford Flowers → кэш-тензор uint8 → батчи прямо на GPU.

8189 картинок при 128 px — около 400 МБ в uint8. Это целиком помещается в память
GPU, поэтому DataLoader с воркерами не нужен: батч = случайные индексы +
случайный flip, всё на устройстве. Препроцессинг (resize короткой стороны +
center crop) делается один раз и кэшируется в .pt (в git не попадает).

Латенты (часть 2) кэшируются так же, но функцию кодирования передаёт
вызывающий (это часть решения, см. latents.py).
"""
from __future__ import annotations

import os
from typing import Callable

import numpy as np
import torch

DATASET = "nkirschi/oxford-flowers"  # бывший nelorth/oxford-flowers (переименован на HF)


def cache_dir() -> str:
    from .config import in_colab
    if in_colab():   # локальный диск своей VM: быстрее Drive и нет гонки между машинами
        return "/content/cache"
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "cache"))


def _resize_center_crop(img, res: int) -> np.ndarray:
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = res / min(w, h)
    img = img.resize((max(res, round(w * s)), max(res, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - res) // 2, (h - res) // 2
    return np.asarray(img.crop((left, top, left + res, top + res)), dtype=np.uint8)


def load_images(res: int, use_test_split: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Возвращает (images uint8 [N,3,res,res], labels int64 [N]) на CPU; кэширует."""
    os.makedirs(cache_dir(), exist_ok=True)
    path = os.path.join(cache_dir(), f"flowers_{res}{'_all' if use_test_split else ''}.pt")
    if os.path.exists(path):
        d = torch.load(path)
        return d["images"], d["labels"]
    from datasets import load_dataset
    splits = ["train", "test"] if use_test_split else ["train"]
    imgs, labels = [], []
    for sp in splits:
        ds = load_dataset(DATASET, split=sp)
        for ex in ds:
            imgs.append(_resize_center_crop(ex["image"], res))
            labels.append(int(ex["label"]))
    images = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
    labels_t = torch.tensor(labels, dtype=torch.long)
    torch.save({"images": images, "labels": labels_t}, path)
    return images, labels_t


@torch.no_grad()
def build_latent_copies(images_src: torch.Tensor, out_res: int, copies: int, aug_cfg,
                        encode_fn: Callable[[torch.Tensor], torch.Tensor], device,
                        batch: int = 64, seed: int = 0) -> dict:
    """K копий каждой картинки (копия 0 — чистая, остальные аугментированы) → латенты.

    images_src: uint8 [N,3,H,W] (H = src_scale·out_res). encode_fn: float [-1,1] [b,3,out,out] → латент.
    Возвращает {"latents": [N·K,...] fp16, "aug": [N·K, AUG_DIM], "img_idx": [N·K]}
    (img_idx — номер исходной картинки: train/val делятся ПО КАРТИНКАМ, без утечки копий).
    """
    from .augment import augment
    g = torch.Generator(device=device).manual_seed(seed)
    lats, augs, idxs = [], [], []
    N = images_src.shape[0]
    for k in range(copies):
        for i in range(0, N, batch):
            x = images_src[i:i + batch].to(device).float().div(127.5).sub(1)
            x, a = augment(x, out_res, aug_cfg, g=g, enabled=(k > 0 and aug_cfg is not None))
            lats.append(encode_fn(x).half().cpu())
            augs.append(a.cpu())
            idxs.append(torch.arange(i, min(i + batch, N)))
    return {"latents": torch.cat(lats), "aug": torch.cat(augs), "img_idx": torch.cat(idxs)}


def cached_tensor(name: str, fn: Callable[[], torch.Tensor]) -> torch.Tensor:
    """Посчитать fn() один раз и хранить на диске (например, латенты VAE)."""
    os.makedirs(cache_dir(), exist_ok=True)
    path = os.path.join(cache_dir(), name + ".pt")
    if os.path.exists(path):
        return torch.load(path)
    t = fn()
    tmp = f"{path}.tmp{os.getpid()}"   # атомарно: прерванная запись не оставит битый кэш
    torch.save(t, tmp)
    os.replace(tmp, path)
    return t


class GPUBatcher:
    """Бесконечный итератор батчей (x, y, aug) из тензоров на устройстве.

    Пиксели: data — uint8 [N,3,H,W] в src-разрешении; при aug_cfg аугментация на лету
             (каждый батч — новые случайные параметры) → x [B,3,out_res,out_res] в [-1,1].
    Латенты: data — float [N,4,h,w], aug_vecs — заранее посчитанные векторы aug (или None).
    aug в выдаче — float [B, AUG_DIM] или None (= чистые данные).
    """

    def __init__(self, data: torch.Tensor, labels: torch.Tensor, batch_size: int,
                 device: torch.device, out_res: int | None = None, aug_cfg=None,
                 hflip: bool = True, aug_vecs: torch.Tensor | None = None, seed: int = 0):
        self.data = data.to(device)
        self.labels = labels.to(device)
        self.aug_vecs = aug_vecs.to(device) if aug_vecs is not None else None
        self.bs, self.out_res, self.aug_cfg, self.hflip = batch_size, out_res, aug_cfg, hflip
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.device = device

    def __len__(self) -> int:
        return self.data.shape[0]

    def __iter__(self):
        return self

    def __next__(self):
        idx = torch.randint(0, self.data.shape[0], (self.bs,), device=self.device, generator=self.g)
        x, y = self.data[idx], self.labels[idx]
        if x.dtype != torch.uint8:                       # латенты: аугментация уже «внутри»
            return x, y, (self.aug_vecs[idx] if self.aug_vecs is not None else None)
        x = x.float().div_(127.5).sub_(1.0)
        if self.aug_cfg is not None:
            from .augment import augment
            x, aug = augment(x, self.out_res, self.aug_cfg, g=self.g)
            return x, y, aug
        if self.hflip:
            flip = torch.rand(self.bs, device=self.device, generator=self.g) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        if self.out_res is not None and x.shape[-1] != self.out_res:
            x = torch.nn.functional.interpolate(x, size=self.out_res, mode="bilinear",
                                                antialias=True, align_corners=False)
        return x, y, None
