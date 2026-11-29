"""Проверка: переносится ли LR по ширине для Muon + muP (vs AdamW SP/muP).

НЕ часть решения ДЗ: generic pre-LN трансформер и простой conditional flow
matching на Oxford Flowers 32×32. Цель — проверить оптимизатор/параметризацию.

Режимы:
  adam_sp        — AdamW на всём, единый LR, стандартная init выхода.
  adam_mup       — AdamW; hidden/output LR = η/m (m = d/d0), выход zero-init.
  muon_spectral  — Muon(hidden, adjust_lr_fn="spectral_unclamped") + AdamW(остальное по muP).
  muon_moonshot  — Muon(hidden, adjust_lr_fn="match_rms_adamw") + AdamW(остальное по muP).
Для muon_* свипается LR Muon; AdamW-часть фиксирована (ADAM_LR_FIXED, выход /m).

Запуск:  python -I hw1/experiments/mup_muon_check.py [--steps 300] [--quick]
Вывод:   hw1/experiments/out/mup_muon_check.{json,png} + таблица в stdout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from common.data import load_images  # noqa: E402

D0 = 64            # базовая ширина (прокси)
DHEAD = 32         # размер головы фиксирован, число голов растёт с шириной
DEPTH = 4
PATCH = 4
RES = 32
ADAM_LR_FIXED = 2 ** -9


def sinusoid(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * freqs[None]  # t ∈ [0,1] без ×1000 (совет из research)
    return torch.cat([a.sin(), a.cos()], dim=-1)


class Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.h = d // DHEAD

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, DHEAD).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)  # 1/sqrt(DHEAD): DHEAD фиксирован
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class Net(nn.Module):
    def __init__(self, d: int, mup: bool):
        super().__init__()
        n_tok, pdim = (RES // PATCH) ** 2, 3 * PATCH * PATCH
        self.d = d
        self.patch = nn.Linear(pdim, d)                      # input
        self.pos = nn.Parameter(torch.randn(n_tok, d) * 0.02)  # input
        self.t1, self.t2 = nn.Linear(64, d), nn.Linear(d, d)  # input, hidden
        self.blocks = nn.ModuleList(Block(d) for _ in range(DEPTH))
        self.ln_out = nn.LayerNorm(d)
        self.out = nn.Linear(d, pdim)                         # output
        if mup:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self._probe = {}

    def roles(self) -> dict[str, str]:
        r = {}
        for n, p in self.named_parameters():
            if p.ndim < 2:
                r[n] = "vector"
            elif n.startswith(("patch.", "t1.")) or n == "pos":
                r[n] = "input"
            elif n.startswith("out."):
                r[n] = "output"
            else:
                r[n] = "hidden"
        return r

    def forward(self, x, t):
        B = x.shape[0]
        p = x.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)          # B,3,8,8,4,4
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(B, -1, 3 * PATCH * PATCH)
        h = self.patch(p) + self.pos + self.t2(F.silu(self.t1(sinusoid(t))))[:, None]
        self._probe["emb"] = h.detach().pow(2).mean().sqrt()
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_out(h)
        self._probe["hid"] = h.detach().pow(2).mean().sqrt()
        o = self.out(h)
        self._probe["out"] = o.detach().pow(2).mean().sqrt()
        o = o.view(B, RES // PATCH, RES // PATCH, 3, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5)
        return o.reshape(B, 3, RES, RES)


def build_opts(model: Net, mode: str, lr: float):
    m = model.d / D0
    roles = model.roles()
    params = dict(model.named_parameters())
    if mode == "adam_sp":
        return [torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0)]
    if mode == "adam_mup":
        groups = {"in": [], "scaled": []}
        for n, p in params.items():
            groups["scaled" if roles[n] in ("hidden", "output") else "in"].append(p)
        return [torch.optim.AdamW([{"params": groups["in"], "lr": lr},
                                   {"params": groups["scaled"], "lr": lr / m}],
                                  betas=(0.9, 0.95), weight_decay=0)]
    adjust = {"muon_spectral": "spectral_unclamped", "muon_moonshot": "match_rms_adamw"}[mode]
    hidden = [p for n, p in params.items() if roles[n] == "hidden"]
    rest_in = [p for n, p in params.items() if roles[n] in ("input", "vector")]
    rest_out = [p for n, p in params.items() if roles[n] == "output"]
    return [
        torch.optim.Muon(hidden, lr=lr, weight_decay=0, adjust_lr_fn=adjust),
        torch.optim.AdamW([{"params": rest_in, "lr": ADAM_LR_FIXED},
                           {"params": rest_out, "lr": ADAM_LR_FIXED / m}],
                          betas=(0.9, 0.95), weight_decay=0),
    ]


def run(data, mode, width, lr, steps, bs, device, seed=0):
    torch.manual_seed(seed)
    model = Net(width, mup=(mode != "adam_sp")).to(device)
    opts = build_opts(model, mode, lr)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    g = torch.Generator(device=device).manual_seed(1234)  # одинаковые данные/шум во всех прогонах
    losses, probes = [], {}
    for step in range(steps):
        warm = min(1.0, (step + 1) / (steps // 10))
        for o, bl in zip(opts, base_lrs):
            for grp, b in zip(o.param_groups, bl):
                grp["lr"] = b * warm
        idx = torch.randint(0, data.shape[0], (bs,), device=device, generator=g)
        x1 = data[idx]
        x0 = torch.randn(x1.shape, device=device, generator=g)
        t = torch.rand(bs, device=device, generator=g)
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
        loss = F.mse_loss(model(xt, t), x1 - x0)
        if not torch.isfinite(loss):
            return {"loss": float("inf"), "probes": probes}
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts:
            o.step()
        losses.append(loss.item())
        if step in (0, 10, steps - 1):
            probes[step] = {k: v.item() for k, v in model._probe.items()}
    tail = losses[-max(10, steps // 6):]
    return {"loss": sum(tail) / len(tail), "probes": probes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda")
    imgs, _ = load_images(RES)
    data = imgs.to(device).float().div(127.5).sub(1)

    widths = [64, 128, 256, 512] if not args.quick else [64, 256]
    grids = {  # log2 LR
        "adam_sp": range(-14, -5),
        "adam_mup": range(-14, -5),
        "muon_spectral": range(-10, -1),
        "muon_moonshot": range(-14, -5),
    }
    if args.quick:
        grids = {k: list(v)[::2] for k, v in grids.items()}
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, "mup_muon_check.json")
    res = json.load(open(jpath)) if os.path.exists(jpath) else {}   # resume
    t0 = time.time()
    for mode, grid in grids.items():
        for w in widths:
            g_w = list(grid)
            if w >= 512 and str(w // 2) in res.get(mode, {}):
                # ноутбучный GPU троттлит: на максимальной ширине — 5 точек вокруг оптимума w/2
                prev = res[mode][str(w // 2)]
                e_best = int(min(prev, key=lambda e: prev[e]["loss"]))
                g_w = [e for e in g_w if abs(e - e_best) <= 2]
            for e in g_w:
                if str(e) in res.get(mode, {}).get(str(w), {}):
                    continue
                r = run(data, mode, w, 2.0 ** e, args.steps, args.bs, device)
                res.setdefault(mode, {}).setdefault(str(w), {})[str(e)] = r
                print(f"[{time.time()-t0:6.0f}s] {mode:14s} w={w:4d} lr=2^{e:<4d} loss={r['loss']:.4f}",
                      flush=True)
            with open(os.path.join(out_dir, "mup_muon_check.json"), "w") as f:
                json.dump(res, f)
    summarize(res, widths, out_dir)


def summarize(res, widths, out_dir):
    print("\n=== Итог: оптимальный log2(LR) по ширине; потеря от переноса LR с w=64 на w_max ===")
    wmax = str(widths[-1])
    for mode, byw in res.items():
        best = {}
        for w, byl in byw.items():
            e, r = min(byl.items(), key=lambda kv: kv[1]["loss"])
            best[w] = (int(e), r["loss"])
        e64 = str(best[str(widths[0])][0])
        transferred = byw[wmax][e64]["loss"]
        opt = best[wmax][1]
        pen = (transferred / opt - 1) * 100 if math.isfinite(transferred) else float("inf")
        print(f"{mode:14s} opt log2LR: " + "  ".join(f"w{w}={best[w][0]}" for w in byw)
              + f" | loss@w{wmax}: opt={opt:.4f} transfer={transferred:.4f} (+{pen:.1f}%)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(res), figsize=(5 * len(res), 4), sharey=True)
        for ax, (mode, byw) in zip(axs, res.items()):
            for w, byl in byw.items():
                es = sorted(byl, key=int)
                ls = [min(byl[e]["loss"], 2.0) for e in es]
                ax.plot([int(e) for e in es], ls, marker="o", label=f"w={w}")
            ax.set_title(mode); ax.set_xlabel("log2 LR"); ax.grid(alpha=.3)
        axs[0].set_ylabel("train loss (хвост)"); axs[0].legend()
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "mup_muon_check.png"), dpi=110)
        print("plot:", os.path.join(out_dir, "mup_muon_check.png"))
    except Exception as e:  # график — не критично
        print("plot failed:", e)


if __name__ == "__main__":
    main()
