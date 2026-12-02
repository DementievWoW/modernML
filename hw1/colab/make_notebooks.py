"""Генерирует Colab-запускалки hw1/colab/colab_exp_<имя>.ipynb.

python -I hw1/colab/make_notebooks.py
Правки делать здесь, а не в .ipynb (чтобы оба блокнота оставались одинаковыми по инфраструктуре).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("HW_REPO", "DementievWoW/modernML")   # подставляется при генерации

# Блокнот = своя A100 = одно обучение. Одна задача на bs64 уже загружает A100 примерно на 92 %,
# поэтому вторая на той же карте замедлила бы обе вдвое и делила бы 40 ГБ памяти.
RUN_NAMES = ["R_pixel", "R_latent", "A_pixel", "A_latent", "B_latent", "C_latent"]
RUNS = {r: [r] for r in RUN_NAMES}
PRESETS = json.load(open(os.path.join(HERE, "..", "src", "presets.json"), encoding="utf-8"))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def notebook(idx: str, runs: list[str]) -> dict:
    cells = [
        md(f"""
# ДЗ 1 — эксперимент {idx} на своей A100: {", ".join(runs)}
_Служебный блокнот-запускалка. Пометка для преподавателя MIPT: этот блокнот сгенерирован ИИ (Claude); решение — в `hw1/src/` и основном блокноте._
Вывод каждого обучения пишется в `MyDrive/modernml-weights/hw1/logs/<run>.log` — его в реальном
времени показывает ячейка `live_view` в основном блокноте.
Вся логика в `hw1/src/` репозитория; этот блокнот только готовит среду, запускает обучение
фоновыми процессами, показывает прогресс и **сам отключает GPU по завершении** (экономия юнитов).
"""),
        code("""
# 1. GPU (torch здесь НЕ импортируем: ячейка 4 может поменять его версию)
import subprocess
name = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout.strip()
print(name)
if "A100" not in name:
    print(f"⚠️ выдали {name}, а не A100 — батч тот же (64), качество не изменится, но время будет другим")
"""),
        code("""
# 2. Google Drive (чекпоинты, кэш, сэмплы → MyDrive/modernml-weights/hw1)
from google.colab import drive
drive.mount("/content/drive")
"""),
        code(f"""
# 3. Код из публичного репозитория
import os
REPO = "{REPO}"
if not os.path.exists("/content/repo"):
    !git clone -q https://github.com/{{REPO}}.git /content/repo
else:
    !git -C /content/repo pull -q
!git -C /content/repo log -1 --oneline
"""),
        code("""
# 4. Среда. torch из Colab не трогаем, если он умеет всё нужное (смена torch — минуты и риск
# несовместимости); Muon со spectral-масштабом нужен только запускам B/C. Проверки — в отдельном
# процессе, чтобы ядро не держало старую версию.
import subprocess, sys
def py(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
!pip install -q -U -r /content/repo/hw1/requirements-colab.txt
NEED_MUON = __NEED_MUON__
if NEED_MUON:
    probe = ("import torch; p = [torch.nn.Parameter(torch.zeros(4, 4))]; "
             "torch.optim.Muon(p, lr=1e-3, adjust_lr_fn='spectral_unclamped'); print('ok')")
    if not py(probe).endswith("ok"):
        print("в torch из Colab нет Muon(spectral_unclamped) → ставлю torch 2.15")
        !pip install -q -U "torch==2.15.0"
        print("Muon:", py(probe)[-200:])
print(py("import torch, diffusers, datasets; from diffusers import UNet2DModel, AutoencoderKL, DDPMScheduler; "
         "print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), "
         "'| diffusers', diffusers.__version__, '| datasets', datasets.__version__)")[-600:])
sys.path.insert(0, "/content/repo/hw1/src")
""".replace("__NEED_MUON__", str(any(PRESETS[r].get("optimizer") == "muon" for r in runs)))),
        code(f"""
# 5. Кэш картинок/латентов (K аугментированных копий) — один раз здесь, ДО фоновых процессов
from common.config import get_config
from train import prepare_cache
import torch
RUNS = {runs!r}
os.environ.setdefault("VAE_CHUNK", "64")   # A100 40 ГБ: VAE кусками по 64 картинки (на 6 ГБ по умолчанию 16)
for r in RUNS:
    prepare_cache(get_config(r))
torch.cuda.empty_cache()
"""),
        code("""
# 6. Запуск обучения: по фоновому процессу на конфиг (логи — на Drive)
import subprocess, os, json, time, datetime as dt
LOGS = "/content/drive/MyDrive/modernml-weights/hw1/logs"
os.makedirs(LOGS, exist_ok=True)
STOP_AT = ""        # "09:30" (МСК) — остановить к этому времени; "" = без остановки по часам
MAX_HOURS = 12.0    # страховка: потолок длительности одного обучения, ч (Colab рвёт сессию через 24 ч); 0 = без лимита
BATCH = 64          # замер на A100 (R_pixel, 98k картинок): лучший val при равном времени; 0 = авто-батч
PATIENCE = 20       # ранняя остановка: столько проверок val подряд без улучшения (проверка раз в 1000 шагов)
OVERRIDES = {   # финальные LR/ширины после сетки на прокси: {"A_latent": ["lr=...", "model_kwargs={...}"]}
}
COMMON = [f"batch_size={BATCH}", f"patience={PATIENCE}", "steps=1000000",
          f"gpu_mem_fraction={0.95 / len(RUNS):.3f}"]   # доля памяти GPU на процесс
hours = MAX_HOURS
if STOP_AT:
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=3)))
    stop = now.replace(hour=int(STOP_AT[:2]), minute=int(STOP_AT[3:]), second=0, microsecond=0)
    if stop <= now:
        stop += dt.timedelta(days=1)
    left = (stop - now).total_seconds() / 3600
    hours = min(hours, left) if hours else left
if hours:
    COMMON.append(f"max_hours={hours:.2f}")
print("остановка: ранняя по val" + (f" или через {hours:.2f} ч" if hours else " (лимита по времени нет)"))
procs = {}
for r in RUNS:
    cmd = ["python", "/content/repo/hw1/src/train.py", "--config", r, "--set", *COMMON,
           *OVERRIDES.get(r, [])]
    f = open(f"{LOGS}/{r}.log", "a")
    procs[r] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    print(r, "pid", procs[r].pid)
    time.sleep(20)   # разнести старты: инициализация CUDA/модели не одновременно
"""),
        code("""
# 7. Монитор (обновляется раз в минуту; прервать — Interrupt, процессы продолжат работать)
from common.monitor import watch
watch(RUNS, every=60)
"""),
        code("""
# 8. Итог: коды выхода, хвосты логов, финальные графики
for r, p in procs.items():
    print(r, "exit code:", p.poll())
    print(open(f"{LOGS}/{r}.log").read()[-800:], "\\n" + "-" * 60)
from common.monitor import show
show(RUNS)
"""),
        code("""
# 9. Отключить GPU, когда все процессы завершились (юниты не тратятся впустую).
# Сохранить блокнот (Ctrl+S) ДО этой ячейки, чтобы графики остались в выводах.
import time
while any(p.poll() is None for p in procs.values()):
    time.sleep(60)
from google.colab import runtime
runtime.unassign()
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    for old in ("colab_run_1.ipynb", "colab_run_2.ipynb", "colab_exp_B.ipynb", "colab_exp_C.ipynb", "colab_exp_R.ipynb",
                "colab_exp_A.ipynb", "colab_exp_BC.ipynb"):
        if os.path.exists(os.path.join(HERE, old)):
            os.remove(os.path.join(HERE, old))
    for i, runs in RUNS.items():
        p = os.path.join(HERE, f"colab_exp_{i}.ipynb")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(notebook(i, runs), f, ensure_ascii=False, indent=1)
        print("written", p)
