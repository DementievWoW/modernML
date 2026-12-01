# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Ячейка-монитор: графики всех запусков + последние сетки сэмплов.

В блокноте:
    from common.monitor import watch, show
    watch(["R_pixel", "A_pixel"], every=60)   # живое обновление, пока идут фоновые процессы
    show(["R_pixel", "A_pixel"])              # один раз (финальная картинка остаётся в блокноте)
"""
from __future__ import annotations

import json
import os
import time

from .config import default_runs_root

KEYS = ["val_loss", "loss", "grad_norm", "sec_per_step", "dudt_rms"]


def read_metrics(run: str, root: str | None = None) -> list[dict]:
    path = os.path.join(root or default_runs_root(), run, "metrics.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _ema(xs, a=0.9):
    out, m = [], None
    for x in xs:
        m = x if m is None else a * m + (1 - a) * x
        out.append(m)
    return out


def show(runs: list[str], root: str | None = None, keys=KEYS, samples: bool = True):
    import matplotlib.pyplot as plt
    from IPython.display import Image, display

    root = root or default_runs_root()
    allm = {r: read_metrics(r, root) for r in runs}
    data = {r: [m for m in ms if "loss" in m] for r, ms in allm.items()}          # записи шагов обучения
    vals = {r: [m for m in ms if "val_loss" in m] for r, ms in allm.items()}      # записи проверок val
    src = lambda k: vals if k == "val_loss" else data
    keys = [k for k in keys if any(k in m for ms in src(k).values() for m in ms)]
    if keys:
        fig, axs = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 3.4))
        axs = [axs] if len(keys) == 1 else axs
        for ax, k in zip(axs, keys):
            for r, ms in src(k).items():
                pts = [(m["step"], m[k]) for m in ms if k in m and m[k] is not None]
                if pts:
                    s, v = zip(*pts)
                    ax.plot(s, _ema(v) if k == "loss" else v, label=r)
            ax.set_title(k + (" (EMA)" if k == "loss" else "")); ax.set_xlabel("step"); ax.grid(alpha=.3)
            if k in ("val_loss", "loss", "grad_norm", "dudt_rms"):
                ax.set_yscale("log")
        axs[0].legend(fontsize=8)
        fig.tight_layout(); plt.show()
    for r, ms in data.items():
        last = ms[-1] if ms else {}
        sps = sorted(m["sec_per_step"] for m in ms if m.get("sec_per_step"))
        best = min(vals[r], key=lambda m: m["val_loss"]) if vals[r] else None
        print(f"{r:12s} step={last.get('step', '-'):>7}  loss={last.get('loss', float('nan')):.4f}  "
              + (f"val_min={best['val_loss']:.6f} (шаг {best['step']})  " if best else "")
              + f"{1000 * sps[len(sps) // 2] if sps else 0:.0f} ms/step (медиана)  mem={last.get('mem_gb', '-')} GB")
    if samples:
        for r in runs:
            p = os.path.join(root, r, "samples", "latest.png")
            if os.path.exists(p):
                print(r); display(Image(filename=p, width=360))


def watch(runs: list[str], every: int = 60, root: str | None = None):
    from IPython.display import clear_output
    try:
        while True:
            clear_output(wait=True)
            show(runs, root)
            done = all(any(m.get("event") == "done" for m in read_metrics(r, root)) for r in runs)
            if done:
                print("все запуски завершены"); break
            time.sleep(every)
    except KeyboardInterrupt:
        pass
