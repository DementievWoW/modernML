"""Своя архитектура (пишет автор решения). + советовался с клодом, важная штука, хочу в магистерской использовать далее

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

Архитектура: ViT на 16×16 = 256 токенов с adaLN-zero модуляцией от условия c (t, t − r, класс, aug).
Нулевая инициализация — в четырёх местах: модуляция блоков, модуляция выхода, head, aug_proj.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.augment import AUG_DIM

D_HEAD = 32      # размер головы фиксирован: число голов растёт с шириной
T_FEATS = 64     # синусоидальных признаков на одну величину (t или t − r)


def _zero_(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _sincos_1d(pos: torch.Tensor, dim: int) -> torch.Tensor:
    """pos [N] → [N, dim]: первая половина sin, вторая cos."""
    omega = 1.0 / 10000 ** (torch.arange(dim // 2, dtype=torch.float32) / (dim // 2))
    ang = pos.float()[:, None] * omega[None]
    return torch.cat([ang.sin(), ang.cos()], dim=1)


def sincos_2d(grid: int, dim: int) -> torch.Tensor:
    """Фиксированный 2D sin-cos позиционный код → [1, grid·grid, dim]."""
    assert dim % 4 == 0, "width должен делиться на 4"
    coords = torch.arange(grid, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")      # токен n = i·grid + j
    emb = torch.cat([_sincos_1d(yy.reshape(-1), dim // 2),
                     _sincos_1d(xx.reshape(-1), dim // 2)], dim=1)
    return emb[None]


def time_features(t: torch.Tensor, max_freq: float) -> torch.Tensor:
    """t [B] в [0, 1] → [B, T_FEATS]. БЕЗ масштаба ×1000; частоты в лог-шкале от 1 до max_freq.

    max_freq задаёт крутизну условия по t: MeanFlow взрывается при слишком крутой (замер research:
    масштаб 1000 — взрыв, 1 — ровно), поэтому по умолчанию 8, а не 64.
    """
    t = t.float().reshape(-1, 1)                                # float32 и под autocast
    freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), T_FEATS // 2, device=t.device))
    ang = t * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=1)


class Block(nn.Module):
    def __init__(self, dim: int, res_scale: float, qk_norm: bool):
        super().__init__()
        self.heads, self.res_scale, self.qk_norm = dim // D_HEAD, res_scale, qk_norm
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mod = _zero_(nn.Linear(dim, 6 * dim))
        # q, k, v — раздельные матрицы: Muon ортогонализует каждую матрицу целиком, слитая 3D×D
        # связала бы q, k и v между собой и получила бы спектральный множитель √3 вместо 1
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        if qk_norm:
            self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))

    def attention(self, a: torch.Tensor) -> torch.Tensor:
        """[B, N, D] → [B, N, D], вручную (без F.scaled_dot_product_attention)."""
        B, N, D = a.shape
        split = lambda z: z.reshape(B, N, self.heads, D_HEAD).transpose(1, 2)
        q, k, v = split(self.q(a)), split(self.k(a)), split(self.v(a))   # каждый [B, heads, N, D_HEAD]
        if self.qk_norm:
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            logits = (q @ k.transpose(-2, -1)) * self.log_tau.exp()
        else:
            logits = (q @ k.transpose(-2, -1)) / math.sqrt(D_HEAD)
        out = logits.softmax(dim=-1) @ v                        # [B, heads, N, D_HEAD]
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """h [B, N, D], c [B, D]."""
        shift1, scale1, gate1, shift2, scale2, gate2 = \
            self.mod(F.silu(c))[:, None, :].chunk(6, dim=-1)    # каждый [B, 1, D]
        a = self.norm1(h) * (1 + scale1) + shift1
        h = h + self.res_scale * gate1 * self.attention(a)
        m = self.norm2(h) * (1 + scale2) + shift2
        h = h + self.res_scale * gate2 * self.fc2(F.gelu(self.fc1(m)))
        return h


class MyModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        kw = dict(width=384, depth=12, base_width=128, base_depth=12, qk_norm=False, t_max_freq=8.0)
        if cfg.debug:
            kw.update(width=128, depth=4, base_depth=4)
        kw.update(cfg.model_kwargs or {})
        self.width, self.base_width = kw["width"], kw["base_width"]
        self.t_max_freq = float(kw["t_max_freq"])
        assert self.width % D_HEAD == 0, f"width должен делиться на {D_HEAD}"
        C, H, W = cfg.data_shape
        assert H == W and H % 16 == 0, "ожидается квадратный вход со стороной, кратной 16"
        self.C, self.p, self.grid = C, H // 16, 16           # всегда 16×16 = 256 токенов
        D, patch_dim = self.width, self.p * self.p * C

        self.patch_embed = nn.Linear(patch_dim, D)
        self.register_buffer("pos", sincos_2d(self.grid, D), persistent=False)
        self.t_in = nn.Linear(2 * T_FEATS, D)                # признаки t и t − r
        self.t_hid = nn.Linear(D, D)
        self.num_classes = cfg.num_classes if cfg.class_cond else None
        self.cls_emb = nn.Embedding(cfg.num_classes + 1, D) if cfg.class_cond else None
        self.aug_proj = _zero_(nn.Linear(AUG_DIM, D))
        self.blocks = nn.ModuleList(
            Block(D, kw["base_depth"] / kw["depth"], kw["qk_norm"]) for _ in range(kw["depth"]))
        self.norm_out = nn.LayerNorm(D, elementwise_affine=False)
        self.mod_out = _zero_(nn.Linear(D, 2 * D))
        self.head = _zero_(nn.Linear(D, patch_dim))
        for mod in self.modules():                           # все bias = 0 (чище для muP)
            if isinstance(mod, nn.Linear):
                nn.init.zeros_(mod.bias)
        if self.cls_emb is not None:                         # иначе класс на старте громче времени
            nn.init.normal_(self.cls_emb.weight, std=0.02)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, H, W] → [B, N, p·p·C]."""
        B, g, p = x.shape[0], self.grid, self.p
        x = x.reshape(B, self.C, g, p, g, p)                    # [B, C, gh, ph, gw, pw]
        x = x.permute(0, 2, 4, 3, 5, 1)                         # [B, gh, gw, ph, pw, C]
        return x.reshape(B, g * g, p * p * self.C)

    def unpatchify(self, h: torch.Tensor) -> torch.Tensor:
        """[B, N, p·p·C] → [B, C, H, W]; точно обратна patchify."""
        B, g, p = h.shape[0], self.grid, self.p
        h = h.reshape(B, g, g, p, p, self.C)                    # [B, gh, gw, ph, pw, C]
        h = h.permute(0, 5, 1, 3, 2, 4)                         # [B, C, gh, ph, gw, pw]
        return h.reshape(B, self.C, g * p, g * p)

    def condition(self, t, r, y, aug) -> torch.Tensor:
        """→ c [B, D]."""
        if r is None:
            r = t
        feats = torch.cat([time_features(t, self.t_max_freq),
                           time_features(t - r, self.t_max_freq)], dim=1)   # [B, 128]
        c = self.t_hid(F.silu(self.t_in(feats)))
        if self.cls_emb is not None:
            if y is None:
                y = torch.full((c.shape[0],), self.num_classes, device=c.device, dtype=torch.long)
            c = c + self.cls_emb(y)
        if aug is not None:
            c = c + self.aug_proj(aug)
        return c

    def forward(self, x, t, r=None, y=None, aug=None):
        c = self.condition(t, r, y, aug)
        h = self.patch_embed(self.patchify(x)) + self.pos
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.mod_out(F.silu(c))[:, None, :].chunk(2, dim=-1)
        h = self.head(self.norm_out(h) * (1 + scale) + shift)
        return self.unpatchify(h)

    def param_roles(self) -> dict[str, str]:
        input_names = {"patch_embed.weight", "t_in.weight", "cls_emb.weight", "aug_proj.weight"}
        roles = {}
        for name, p in self.named_parameters():
            if name.endswith(".bias") or p.ndim < 2:            # включая log_tau
                roles[name] = "vector"
            elif name in input_names:
                roles[name] = "input"
            elif name == "head.weight":
                roles[name] = "output"
            else:
                assert p.ndim == 2, f"hidden-параметр {name} не 2D: {tuple(p.shape)}"
                roles[name] = "hidden"
        return roles
