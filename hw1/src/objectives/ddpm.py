"""DDPM (ε-pred) — часть 1.

Контракт (см. objectives/__init__.py):
  * loss(model, x, y, aug) -> (loss, logs): зашумление x_t по расписанию, предсказание ε,
    MSE с min-SNR-γ взвешиванием; модели передаётся t ∈ [0,1] (timestep / T);
  * sample(model, n, shape, device, y): обратный процесс через diffusers DDPMScheduler
    (в части 3 он заменяется на другие scheduler'ы с тем же конфигом).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler


def _get(cfg, key, default):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class DDPM:
    def __init__(self, cfg):
        self.cfg = cfg
        kw = _get(cfg, "objective_kwargs", None) or {}   # настройки цели из пресета
        self.T = int(_get(kw, "num_train_timesteps", 1000))
        self.min_snr_gamma = _get(kw, "min_snr_gamma", 5.0)  # None/0 -> обычный MSE
        self.num_inference_steps = int(_get(kw, "num_inference_steps", _get(cfg, "sample_steps", self.T)))

        sched_kwargs = dict(
            num_train_timesteps=self.T,
            beta_schedule=_get(kw, "beta_schedule", "linear"),  # "linear" | "squaredcos_cap_v2"
            beta_start=float(_get(kw, "beta_start", 1e-4)),
            beta_end=float(_get(kw, "beta_end", 2e-2)),
            prediction_type="epsilon",
            # обрезка x0 до [-1, 1] верна только для пикселей; у латентов другой диапазон
            clip_sample=bool(_get(kw, "clip_sample", _get(cfg, "space", "pixel") == "pixel")),
            variance_type=_get(kw, "variance_type", "fixed_small"),
        )
        # Отдельные экземпляры: set_timesteps() при сэмплинге мутирует состояние scheduler'а.
        self.scheduler = DDPMScheduler(**sched_kwargs)
        self.sample_scheduler = DDPMScheduler(**sched_kwargs)

        ac = self.scheduler.alphas_cumprod.float()
        self._snr = ac / (1.0 - ac)  # SNR(t) = ᾱ_t / (1 - ᾱ_t)

    # ------------------------------------------------------------------ train
    def _t_model(self, t: torch.Tensor) -> torch.Tensor:
        """Дискретный timestep -> t ∈ [0, 1] для модели."""
        return t.float() / self.T

    def loss(self, model, x, y=None, aug=None):
        # x уже аугментирован батчером; aug — вектор параметров искажения [B, 8], условие для модели
        b = x.shape[0]
        t = torch.randint(0, self.T, (b,), device=x.device, dtype=torch.long)
        noise = torch.randn_like(x)
        x_t = self.scheduler.add_noise(x, noise, t)

        eps_pred = model(x_t, self._t_model(t), y=y, aug=aug)

        # поэлементный MSE -> среднее по всем осям кроме батча
        mse = F.mse_loss(eps_pred.float(), noise.float(), reduction="none")
        mse = mse.mean(dim=tuple(range(1, mse.ndim)))
        logs = {"mse": mse.mean().detach()}   # невзвешенный MSE — сравним между запусками

        if self.min_snr_gamma:
            # min-SNR-γ для ε-pred: w_t = min(SNR_t, γ) / SNR_t  (Hang et al., 2023)
            snr = self._snr.to(x.device)[t]
            w = torch.clamp(snr, max=float(self.min_snr_gamma)) / snr
            mse = mse * w

        return mse.mean(), logs

    # ----------------------------------------------------------------- sample
    @torch.no_grad()
    def sample(self, model, n, shape, device, y=None, num_inference_steps=None, generator=None):
        steps = int(num_inference_steps or self.num_inference_steps)
        sched = self.sample_scheduler
        sched.set_timesteps(steps, device=device)

        x = torch.randn((n, *shape), device=device, generator=generator)
        for t in sched.timesteps:
            t_batch = torch.full((n,), int(t), device=device, dtype=torch.long)
            eps = model(x, self._t_model(t_batch), y=y)
            x = sched.step(eps, t, x, generator=generator).prev_sample
        return x
