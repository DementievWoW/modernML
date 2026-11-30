# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Общий цикл обучения для всех запусков ДЗ 1 (R/A/B/C).

Запуск:
    python hw1/src/train.py --config R_pixel [--debug] [--set lr=1e-4 batch_size=0]
    # или из блокнота:  from train import train; train(get_config("A_latent"))

Что делает: данные на GPU (train/val split) → авто-батч (batch_size=0) с масштабированием LR →
AMP (bf16 на A100, fp16+GradScaler на Turing) → clip → шаг всех оптимизаторов → EMA →
metrics.jsonl / сетки сэмплов / val loss на фиксированном шуме → ранняя остановка →
чекпоинт (resume) + лучшие EMA-веса.
Модель и цель подключаются по контрактам из models/ и objectives/.
Контракт цели для валидации: случайность в obj.loss берётся из глобального RNG torch
(torch.randn/rand/randint без своего generator) — тогда val loss детерминирован.
"""
from __future__ import annotations

import argparse
import ast
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.augment import AugConfig  # noqa: E402
from common.config import Config, get_config  # noqa: E402
from common.data import GPUBatcher, build_latent_copies, cached_tensor, load_images  # noqa: E402
from common.ema import EMA  # noqa: E402
from common.logging_utils import MetricsLogger, save_config, save_grid  # noqa: E402
from common.optim import LRSchedule, build_optimizers  # noqa: E402
from models import build_model  # noqa: E402
from objectives import build_objective  # noqa: E402


def _ckpt_path(cfg: Config) -> str:
    return os.path.join(cfg.run_dir, "ckpt.pt")


def _decode_for_grid(cfg: Config, x: torch.Tensor, device) -> torch.Tensor:
    if cfg.space == "latent":
        import latents
        return latents.decode(x, device)
    return x


def _split(n: int, val_fraction: float):
    g = torch.Generator().manual_seed(0)          # один и тот же val для всех запусков
    perm = torch.randperm(n, generator=g)
    k = int(round(n * val_fraction))
    return perm[k:], perm[:k]


def _autocast(device, dtype):
    return torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda")


def find_max_batch(cfg, model, obj, batcher, device, dtype) -> int:
    """Удваивать батч, пока fwd+bwd влезает в память (с запасом ~15%)."""
    total = torch.cuda.get_device_properties(device).total_memory * cfg.gpu_mem_fraction
    bs, best = 16, 0
    while bs <= cfg.batch_cap:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            batcher.bs = bs
            x, y, a = next(batcher)
            with _autocast(device, dtype):
                loss, _ = obj.loss(model, x, y if cfg.class_cond else None, a)
            loss.backward()
            model.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated()
            del x, y, a, loss
            if peak > 0.85 * total:
                break
            best = bs
            if peak * 2.2 > 0.85 * total:      # следующий удвоенный точно не влезет
                break
            bs *= 2
        except torch.OutOfMemoryError:
            break
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    if best == 0:
        raise RuntimeError("даже батч 16 не влезает в память")
    return best


def _scale_lr(cfg: Config, batch: int) -> Config:
    r = batch / cfg.base_batch
    f = {"sqrt": math.sqrt(r), "linear": r, "none": 1.0}[cfg.lr_batch_scaling]
    extra = dict(cfg.extra)
    for k in ("muon_lr", "adam_lr"):
        if k in extra:
            extra[k] = extra[k] * f
    return cfg.replace(lr=cfg.lr * f, batch_size=batch, extra=extra)


@torch.no_grad()
def val_loss(cfg, obj, model, val_x, val_y, device, dtype) -> float:
    """Loss EMA-модели на отложенных картинках с ФИКСИРОВАННЫМ шумом/t (seed) → гладкая кривая."""
    model.eval()
    tot, n = 0.0, 0
    bs = min(cfg.val_batch_size or cfg.batch_size, val_x.shape[0])
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(12345)
        for i in range(cfg.val_batches):
            sl = slice((i * bs) % val_x.shape[0], (i * bs) % val_x.shape[0] + bs)
            x = val_x[sl].float()                     # val — чистые данные (aug=None)
            y = val_y[sl] if cfg.class_cond else None
            if x.shape[0] == 0:
                continue
            # MeanFlow берёт JVP → градиенты не нужны, но forward-AD работает и под no_grad
            with _autocast(device, dtype):
                loss, _ = obj.loss(model, x, y, None)
            tot += loss.float().item() * x.shape[0]
            n += x.shape[0]
    return tot / max(n, 1)


def prepare_cache(cfg: Config) -> None:
    """Подготовить кэш картинок (и латентов) заранее — в основном процессе Colab до запуска
    фоновых обучений, чтобы несколько процессов не писали один и тот же файл одновременно."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src_res = cfg.resolution * (cfg.src_scale if cfg.aug else 1)
    images, _ = load_images(src_res, cfg.use_test_split)
    if cfg.space == "latent":
        import latents
        K = cfg.latent_copies if cfg.aug else 1
        lat_aug = AugConfig(p=cfg.aug_p_latent, hflip=cfg.hflip) if cfg.aug else None
        tag = f"latents_{cfg.resolution}_src{src_res}_k{K}_p{cfg.aug_p_latent if cfg.aug else 0}" \
              f"{'_all' if cfg.use_test_split else ''}"
        cached_tensor(tag, lambda: build_latent_copies(
            images, cfg.resolution, K, lat_aug, lambda x: latents.encode(x, device), device))
    print(f"[{cfg.name}] кэш готов: images {src_res}px" + (" + латенты" if cfg.space == "latent" else ""))


def train(cfg: Config) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.run_dir, exist_ok=True)
    D = cfg.loss_digits
    if device.type == "cuda" and cfg.gpu_mem_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(cfg.gpu_mem_fraction)

    # --- данные: train/val делятся ПО КАРТИНКАМ (копии/аугментации одной картинки — в одной части) ---
    aug_cfg = AugConfig(p=cfg.aug_p, hflip=cfg.hflip) if cfg.aug else None
    src_res = cfg.resolution * (cfg.src_scale if cfg.aug else 1)
    images, labels = load_images(src_res, cfg.use_test_split)
    tr_img, va_img = _split(images.shape[0], cfg.val_fraction)
    if cfg.space == "latent":
        import latents
        K = cfg.latent_copies if cfg.aug else 1
        lat_aug = AugConfig(p=cfg.aug_p_latent, hflip=cfg.hflip) if cfg.aug else None
        tag = f"latents_{cfg.resolution}_src{src_res}_k{K}_p{cfg.aug_p_latent if cfg.aug else 0}" \
              f"{'_all' if cfg.use_test_split else ''}"
        d = cached_tensor(tag, lambda: build_latent_copies(
            images, cfg.resolution, K, lat_aug, lambda x: latents.encode(x, device), device))
        is_val = torch.zeros(images.shape[0], dtype=torch.bool)
        is_val[va_img] = True
        row_val = is_val[d["img_idx"]]
        first_copy = torch.arange(d["latents"].shape[0]) < images.shape[0]
        tr_rows, va_rows = ~row_val, row_val & first_copy          # val — только чистая копия
        batcher = GPUBatcher(d["latents"][tr_rows].float(), labels[d["img_idx"][tr_rows]], 16, device,
                             aug_vecs=d["aug"][tr_rows] if cfg.aug else None, seed=cfg.seed)
        val_x = d["latents"][va_rows].float().to(device)
        val_y = labels[d["img_idx"][va_rows]].to(device)
        n_train = int(tr_rows.sum())
    else:
        batcher = GPUBatcher(images[tr_img], labels[tr_img], 16, device, out_res=cfg.resolution,
                             aug_cfg=aug_cfg, hflip=cfg.hflip, seed=cfg.seed)
        vx = images[va_img].to(device).float().div(127.5).sub(1)
        if vx.shape[-1] != cfg.resolution:
            vx = torch.nn.functional.interpolate(vx, size=cfg.resolution, mode="bilinear",
                                                 antialias=True, align_corners=False)
        val_x, val_y = vx, labels[va_img].to(device)
        n_train = len(tr_img)

    # --- модель / цель ---
    model = build_model(cfg).to(device)
    obj = build_objective(cfg)
    dtype = cfg.dtype
    ck = torch.load(_ckpt_path(cfg), map_location=device) if os.path.exists(_ckpt_path(cfg)) else None

    # --- батч: из чекпоинта (resume) / авто / как задан; LR масштабируется под батч ---
    if ck is not None:
        batch = ck["batch_size"]
    elif cfg.batch_size == 0:
        batch = find_max_batch(cfg, model, obj, batcher, device, dtype)
        print(f"[{cfg.name}] авто-батч: {batch}", flush=True)
    else:
        batch = cfg.batch_size
    if batch != cfg.base_batch and cfg.lr_batch_scaling != "none":
        cfg = _scale_lr(cfg, batch)
    else:
        cfg = cfg.replace(batch_size=batch)
    save_config(cfg, cfg.run_dir)
    batcher.bs = batch

    opts = build_optimizers(cfg, model)
    sched = LRSchedule(cfg, opts)
    ema = EMA(model, cfg.ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and device.type == "cuda"))
    fwd_model = torch.compile(model) if cfg.compile else model
    n_params = sum(p.numel() for p in model.parameters())

    start, best_val, bad_evals = 0, float("inf"), 0
    if ck is not None:
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        for o, sd in zip(opts, ck["opts"]):
            o.load_state_dict(sd)
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start, best_val, bad_evals = ck["step"], ck.get("best_val", best_val), ck.get("bad_evals", 0)
        print(f"[{cfg.name}] resume со шага {start} (best val {best_val:.{D}f})")
        del ck

    logger = MetricsLogger(cfg.run_dir)
    steps_per_epoch = max(1, n_train // batch)
    print(f"[{cfg.name}] params={n_params/1e6:.1f}M batch={batch} lr={cfg.lr:.3e} dtype={dtype} "
          f"aug={'p=' + str(cfg.aug_p) if cfg.aug else 'off'} train/val={n_train}/{val_x.shape[0]} "
          f"шагов/эпоху={steps_per_epoch} run_dir={cfg.run_dir}",
          flush=True)
    if start == 0:
        logger.log(0, event="start", params=n_params, dtype=str(dtype), batch=batch, lr=cfg.lr)

    fixed_y = (torch.arange(cfg.n_samples, device=device) % cfg.num_classes
               if cfg.class_cond else None)
    t0, t_last, loss_ema, stop_reason = time.time(), time.time(), None, "max_steps"

    def save_ckpt(s):
        tmp = _ckpt_path(cfg) + ".tmp"
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                    "opts": [o.state_dict() for o in opts], "scaler": scaler.state_dict(),
                    "step": s, "batch_size": batch, "best_val": best_val, "bad_evals": bad_evals,
                    "config": cfg.to_dict()}, tmp)
        os.replace(tmp, _ckpt_path(cfg))   # атомарно: обрыв Colab не портит чекпоинт

    model.train()
    s = start
    for step in range(start, cfg.steps):
        lr_f = sched.step(step)
        x, y, a = next(batcher)
        with _autocast(device, dtype):
            loss, logs = obj.loss(fwd_model, x, y if cfg.class_cond else None, a)
        for o in opts:
            o.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        for o in opts:
            scaler.unscale_(o)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        for o in opts:
            scaler.step(o)
        scaler.update()
        ema.update(model, step)
        s = step + 1
        ld = loss.detach().float()
        loss_ema = ld if loss_ema is None else loss_ema.lerp(ld, 0.02)   # на GPU, без синхронизации

        if s % cfg.log_every == 0 or s == cfg.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.time() - t_last) / cfg.log_every
            t_last = time.time()
            lv = loss.float().item()
            if not math.isfinite(lv):
                print(f"[{cfg.name}] loss={lv} на шаге {s} — стоп", flush=True)
                logger.log(s, event="diverged")
                stop_reason = "diverged"
                break
            le = loss_ema.item()
            extra ={"mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)} \
                if device.type == "cuda" else {}
            logger.log(s, loss=lv, loss_ema=le, grad_norm=gnorm, lr_factor=lr_f,
                       epoch=s / steps_per_epoch, sec_per_step=round(dt, 4), **extra, **logs)
            print(f"[{cfg.name}] step {s}/{cfg.steps} ep {s/steps_per_epoch:.1f} "
                  f"loss={lv:.{D}f} ema={le:.{D}f} gnorm={gnorm.item():.4f} "
                  f"{dt*1000:.0f} ms/step", flush=True)

        if cfg.eval_every and (s % cfg.eval_every == 0 or s == cfg.steps):
            vl = val_loss(cfg, obj, ema.model, val_x, val_y, device, dtype)
            improved = vl < best_val * (1 - cfg.min_rel_delta)
            if improved:
                best_val, bad_evals = vl, 0
                torch.save(ema.state_dict(), os.path.join(cfg.run_dir, "ema_best.pt"))
            else:
                bad_evals += 1
            logger.log(s, val_loss=vl, best_val=best_val, bad_evals=bad_evals)
            print(f"[{cfg.name}] VAL step {s}: {vl:.{D}f}  best={best_val:.{D}f} "
                  f"{'↓ новый лучший' if improved else f'без улучшения {bad_evals}/{cfg.patience}'}",
                  flush=True)
            if cfg.patience and bad_evals >= cfg.patience:
                stop_reason = "early_stop"

        if s % cfg.sample_every == 0 or s == cfg.steps or stop_reason != "max_steps":
            ema.model.eval()
            with _autocast(device, dtype):
                xs = obj.sample(ema.model, cfg.n_samples, cfg.data_shape, device, y=fixed_y)
            imgs = _decode_for_grid(cfg, xs.float(), device)
            save_grid(imgs, os.path.join(cfg.run_dir, "samples", f"step_{s:07d}.png"))
            save_grid(imgs, os.path.join(cfg.run_dir, "samples", "latest.png"))

        if cfg.max_hours and (time.time() - t0) / 3600 >= cfg.max_hours:
            stop_reason = "time_limit"
        if s % cfg.ckpt_every == 0 or stop_reason != "max_steps":
            save_ckpt(s)
        if stop_reason != "max_steps":
            print(f"[{cfg.name}] остановка: {stop_reason} на шаге {s}", flush=True)
            break

    save_ckpt(s)
    logger.log(s, event="done", reason=stop_reason, best_val=best_val)
    torch.save(ema.state_dict(), os.path.join(cfg.run_dir, "ema_final.pt"))
    return cfg.run_dir


def _parse_set(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="переопределения: key=value")
    a = ap.parse_args()
    train(get_config(a.config, debug=a.debug, **_parse_set(a.set)))
