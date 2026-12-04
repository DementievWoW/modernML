# Пометка для преподавателя MIPT: эта часть кода сгенерирована ИИ (Claude).
"""Замер скорости шага обучения под конкретную карту (для G4 / Blackwell, но работает на любой).

    python src/bench_speed.py --config R_latent [--batch 64] [--steps 60] [--variants base,cudnn,...]

Данные синтетические (латенты ~ N(0,1) нужной формы), VAE и диск не нужны: меряется только шаг
«forward → loss → backward → clip → AdamW → EMA» с теми же модулями, что в train.py.
Каждый вариант — свежая модель; время — медиана по шагам после прогрева, с cuda.synchronize.

Варианты (каждый включает все предыдущие, кроме `base`):
    base      как сейчас в train.py (bf16 autocast на Ampere+/Blackwell)
    cudnn     + cudnn.benchmark и TF32 для матмулов вне autocast
    cl        + channels_last (свёртки UNet на тензорных ядрах)
    fused     + AdamW(fused=True)
    compile   + torch.compile(model)
Числа обучения от вариантов не меняются, кроме шума округления (TF32/bf16).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.augment import AUG_DIM  # noqa: E402
from common.config import get_config  # noqa: E402
from common.ema import EMA  # noqa: E402
from models import build_model  # noqa: E402
from objectives import build_objective  # noqa: E402

ORDER = ["base", "cudnn", "cl", "fused", "compile"]


def run_variant(cfg, variant: str, batch: int, steps: int, warmup: int, device) -> dict:
    level = ORDER.index(variant)
    torch.backends.cudnn.benchmark = level >= 1
    torch.backends.cuda.matmul.allow_tf32 = level >= 1
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high" if level >= 1 else "highest")

    torch.manual_seed(0)
    model = build_model(cfg).to(device)
    obj = build_objective(cfg)
    cl = level >= 2
    if cl:
        model = model.to(memory_format=torch.channels_last)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=tuple(cfg.betas),
                            weight_decay=cfg.weight_decay, fused=level >= 3)
    ema = EMA(model, cfg.ema_decay)
    fwd = torch.compile(model) if level >= 4 else model
    dtype = cfg.dtype
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    x = torch.randn(batch, *cfg.data_shape, device=device)
    if cl:
        x = x.contiguous(memory_format=torch.channels_last)
    a = torch.randn(batch, AUG_DIM, device=device) if cfg.aug else None
    torch.cuda.reset_peak_memory_stats()

    times = []
    t_compile = None
    for i in range(warmup + steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=dtype):
            loss, _ = obj.loss(fwd, x, None, a)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        ema.update(model, i)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i == 0:
            t_compile = dt
        if i >= warmup:
            times.append(dt)
    ms = statistics.median(times) * 1000
    return {"variant": variant, "batch": batch, "ms_step": round(ms, 1),
            "img_s": round(batch / (ms / 1000)), "first_step_s": round(t_compile, 1),
            "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "loss_finite": bool(torch.isfinite(loss).item())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="R_latent")
    ap.add_argument("--batch", type=int, nargs="+", default=[64])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--variants", default=",".join(ORDER))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("нужна CUDA-карта")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    cfg = get_config(args.config)
    info = {"gpu": props.name, "capability": f"{props.major}.{props.minor}",
            "mem_gb": round(props.total_memory / 2**30, 1), "torch": torch.__version__,
            "cuda": torch.version.cuda, "dtype": str(cfg.dtype), "config": cfg.name}
    print(json.dumps(info, ensure_ascii=False), flush=True)

    rows = []
    for b in args.batch:
        for v in args.variants.split(","):
            try:
                r = run_variant(cfg, v, b, args.steps, args.warmup, device)
            except Exception as e:                      # compile или нехватка памяти не должны ронять остальное
                r = {"variant": v, "batch": b, "error": f"{type(e).__name__}: {str(e)[:120]}"}
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
            torch.cuda.empty_cache()

    print(f"\n{'вариант':8} {'батч':>5} {'мс/шаг':>8} {'карт/с':>8} {'1-й шаг, с':>11} {'память, ГБ':>11}")
    for r in rows:
        if "error" in r:
            print(f"{r['variant']:8} {r['batch']:>5}  ошибка: {r['error']}")
        else:
            print(f"{r['variant']:8} {r['batch']:>5} {r['ms_step']:>8} {r['img_s']:>8} "
                  f"{r['first_step_s']:>11} {r['mem_gb']:>11}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"info": info, "rows": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
