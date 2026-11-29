"""Своя архитектура (пишет автор решения).

Контракт, который ждут train.py и common/optim.py:

    class MyModel(nn.Module):
        def __init__(self, cfg): ...            # cfg.data_shape, cfg.model_kwargs, cfg.class_cond
        width: int                              # текущая ширина
        base_width: int                         # ширина прокси, на которой подбирали LR (m = width/base_width)

        def forward(self, x, t, r=None, y=None, aug=None) -> Tensor   # та же форма, что x
            # t, r ∈ [0, 1] float [B]  (без ×1000 — для MeanFlow это критично)
            # r=None → обычная диффузия/flow; MeanFlow передаёт r ≤ t
            # y: int [B] или None (класс; num_classes = «пустой» для CFG)
            # aug: float [B, AUG_DIM=8] параметры аугментации или None (= нули, чистые данные);
            #      подаётся как ещё одно условие (как t/класс), см. common/augment.py

        def param_roles(self) -> dict[str, str]  # имя параметра → input|hidden|output|vector

Требования под MeanFlow (JVP через torch.func.jvp):
  * attention — только через math-бэкенд SDPA или вручную (fused SDPA падает под forward-AD,
    проверено на torch 2.15);
  * без in-place операций в forward, без BatchNorm.
"""
from __future__ import annotations

import torch.nn as nn


class MyModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("своя архитектура — часть решения")
