# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Конфиги запусков ДЗ 1 и DEBUG-режим.

Один `Config` описывает один запуск обучения. Пресеты R/A/B/C — матрица
экспериментов (см. README в hw1/). DEBUG-режим уменьшает модель, разрешение и
число шагов, чтобы весь пайплайн прогонялся локально на RTX 2060 за минуты.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any

import torch


def in_colab() -> bool:
    # Не проверять наличие /content: локально такая папка тоже бывает (проект CV).
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def default_runs_root() -> str:
    """Куда пишутся run-папки: на Drive в Colab, локально — в hw1/runs."""
    if in_colab():
        return "/content/drive/MyDrive/modernml-weights/hw1/runs"
    return os.path.join(os.path.dirname(__file__), "..", "..", "runs")


def auto_dtype() -> torch.dtype:
    """bf16 там, где он аппаратный (A100/L4), иначе fp16 (Turing: RTX 2060, T4).

    На 2060 bf16 эмулируется: замер 2.3 TFLOPS против 12.9 у fp16.
    """
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


@dataclass
class Config:
    name: str = "R"
    # --- данные ---
    space: str = "pixel"          # "pixel" | "latent"
    resolution: int = 64          # разрешение картинки (для latent — вход VAE, латент = res/8)
    use_test_split: bool = True   # генеративной модели можно учиться и на test (итого 8189)
    hflip: bool = True
    # --- аугментации без утечки (EDM): параметры подаются модели вектором aug ---
    aug: bool = True
    aug_p: float = 0.15            # вероятность каждого преобразования
    src_scale: int = 2             # исходники кэшируются в src_scale×resolution (запас под кроп/масштаб)
    latent_copies: int = 8         # для латентов: K копий на картинку (1-я — чистая) → ~65k
    aug_p_latent: float = 0.3      # p для копий 2..K (при 0.15 44% копий вышли бы чистыми дублями)
    # --- модель / цель ---
    model: str = "baseline_unet"  # "baseline_unet" | "mine"
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    objective: str = "ddpm"       # "ddpm" | "meanflow"
    objective_kwargs: dict[str, Any] = field(default_factory=dict)
    class_cond: bool = False      # доп. задание: условие на label (102 класса)
    num_classes: int = 102
    # --- оптимизация ---
    optimizer: str = "adamw"      # "adamw" | "muon"
    muon_adjust_lr: str = "spectral_unclamped"  # | "match_rms_adamw" (Moonshot) | "original"
    mup: bool = False             # модель отдаёт param-группы с muP-множителями LR
    lr: float = 2e-4
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    batch_size: int = 64           # замер на A100: лучший val при равном времени; 0 = авто (максимальный)
    batch_cap: int = 4096          # потолок авто-подбора
    base_batch: int = 128          # батч, на котором подбирали LR (прокси)
    lr_batch_scaling: str = "sqrt"  # "sqrt" | "linear" | "none": lr *= f(batch/base_batch)
    steps: int = 20_000            # максимум шагов (ранняя остановка может закончить раньше)
    max_hours: float = 0.0         # 0 = без лимита по времени (Colab Pro+ — до 24 ч)
    # --- валидация и ранняя остановка ---
    val_fraction: float = 0.05     # отложенная доля картинок (фиксированная, seed=0)
    val_batches: int = 8           # сколько батчей val считать (с фиксированным шумом/t)
    val_batch_size: int = 0        # 0 = как batch_size; фиксировать при сравнении запусков с разным батчем
    eval_every: int = 1_000
    patience: int = 10             # сколько eval подряд без улучшения → стоп (0 = выкл)
    min_rel_delta: float = 1e-3    # улучшение засчитывается, если val < best·(1 − min_rel_delta)
    loss_digits: int = 8           # знаков после запятой в выводе loss
    warmup_steps: int = 500
    lr_schedule: str = "constant"  # "constant" | "cosine"
    grad_clip: float = 1.0
    ema_decay: float = 0.9995
    # --- служебное ---
    seed: int = 0
    log_every: int = 50
    sample_every: int = 2_000
    ckpt_every: int = 2_000
    n_samples: int = 64
    sample_steps: int = 1000       # шагов сэмплера для DDPM (для MeanFlow берётся из objective)
    compile: bool = False
    gpu_mem_fraction: float = 1.0  # доля памяти GPU на этот процесс (2 обучения на одной A100 → 0.5)
    runs_root: str = field(default_factory=default_runs_root)
    debug: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def run_dir(self) -> str:
        suffix = "_debug" if self.debug else ""
        return os.path.abspath(os.path.join(self.runs_root, self.name + suffix))

    @property
    def dtype(self) -> torch.dtype:
        return auto_dtype()

    @property
    def data_shape(self) -> tuple[int, int, int]:
        if self.space == "latent":
            return (4, self.resolution // 8, self.resolution // 8)
        return (3, self.resolution, self.resolution)

    def replace(self, **kw) -> "Config":
        return dataclasses.replace(self, **kw)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["run_dir"] = self.run_dir
        d["dtype"] = str(self.dtype)
        return d


# --- Матрица экспериментов -------------------------------------------------
# Гиперпараметры (lr, ширина и т.п.) — заглушки: финальные значения приходят
# из сетки LR на прокси (muP-перенос), см. hw1/README.md.

PRESETS_PATH = os.path.join(os.path.dirname(__file__), "..", "presets.json")
_MACHINE_FIELDS = {"runs_root", "debug"}   # зависят от машины/режима — в пресет не пишем


def export_presets(presets: dict[str, Config], path: str = PRESETS_PATH) -> str:
    """Сохранить пресеты из ячейки основного блокнота в src/presets.json.

    Пресеты описываются обычным словарём прямо в блокноте (их видит проверяющий), а этот файл
    нужен фоновым обучениям на A100: они читают пресеты из репозитория. Пишутся только поля,
    отличные от значений по умолчанию, — файл короткий и читаемый в диффе git.
    """
    import json
    default = Config()
    out = {}
    for key, cfg in presets.items():
        d = {}
        for f in dataclasses.fields(Config):
            v = getattr(cfg, f.name)
            if f.name not in _MACHINE_FIELDS and v != getattr(default, f.name):
                d[f.name] = list(v) if isinstance(v, tuple) else v
        out[key] = d
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"пресеты ({len(out)}) → {os.path.abspath(path)}")
    return path


def load_presets(path: str = PRESETS_PATH) -> dict[str, Config]:
    """Пресеты из src/presets.json (читается заново при каждом вызове)."""
    import json
    if not os.path.exists(path):
        raise FileNotFoundError(f"{os.path.abspath(path)} нет — запустите ячейку с PRESETS "
                                "в основном блокноте (export_presets)")
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {k: Config(**{f: tuple(v) if f == "betas" else v for f, v in d.items()})
            for k, d in raw.items()}


def debug_overrides(cfg: Config) -> Config:
    """Маленький прогон для локальной проверки: минуты на 2060."""
    return cfg.replace(
        debug=True,
        resolution=32 if cfg.space == "pixel" else 128,
        batch_size=16,
        steps=200,
        warmup_steps=20,
        base_batch=16,
        batch_cap=64,
        eval_every=50,
        val_batches=2,
        log_every=10,
        sample_every=100,
        ckpt_every=100,
        n_samples=16,
        sample_steps=50,
    )


def get_config(preset: str, /, debug: bool = False, **overrides) -> Config:
    """Пресет + DEBUG + переопределения (в т.ч. name=..., чтобы запустить вариант под другим именем)."""
    presets = load_presets()
    if preset not in presets:
        raise KeyError(f"нет пресета {preset!r}; есть: {sorted(presets)}")
    cfg = presets[preset]
    if debug:
        cfg = debug_overrides(cfg)
    return cfg.replace(**overrides) if overrides else cfg
