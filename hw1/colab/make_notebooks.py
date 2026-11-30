"""Генерирует Colab-запускалки hw1/colab/colab_run_{1,2}.ipynb.

python -I hw1/colab/make_notebooks.py
Правки делать здесь, а не в .ipynb (чтобы оба блокнота оставались одинаковыми по инфраструктуре).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("HW_REPO", "DementievWoW/modernML")   # подставляется при генерации

RUNS = {   # одна G4 (RTX PRO 6000, 96 ГБ) на блокнот; 2 обучения в блокноте делят её память пополам
    "R": ["R_pixel", "R_latent"],
    "A": ["A_pixel", "A_latent"],
    "BC": ["B_latent", "C_latent"],
}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def notebook(idx: str, runs: list[str]) -> dict:
    cells = [
        md(f"""
# ДЗ 1 — эксперимент {idx} на своей G4: {", ".join(runs)}
_Служебный блокнот-запускалка, сделан с помощью ИИ (Claude); решение — в `hw1/src/` и основном блокноте._
Вывод каждого обучения пишется в `MyDrive/modernml-weights/hw1/logs/<run>.log` — его в реальном
времени показывает ячейка `live_view` в основном блокноте.
Вся логика в `hw1/src/` репозитория; этот блокнот только готовит среду, запускает обучение
фоновыми процессами, показывает прогресс и **сам отключает GPU по завершении** (экономия юнитов).
Перед запуском: Colab Secrets → `GH_TOKEN` (fine-grained PAT, read-only на репозиторий), доступ блокноту включён.
"""),
        code("""
# 1. GPU (torch здесь НЕ импортируем: ячейка 4 может поменять его версию)
import subprocess
name = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout.strip()
print(name)
if "RTX PRO 6000" not in name:
    print(f"⚠️ выдали {name}, а не G4 (RTX PRO 6000) — batch_size подберётся сам, но времена будут другими")
"""),
        code("""
# 2. Google Drive (чекпоинты, кэш, сэмплы → MyDrive/modernml-weights/hw1)
from google.colab import drive
drive.mount("/content/drive")
"""),
        code(f"""
# 3. Код из приватного репозитория
import os
from google.colab import userdata
REPO = "{REPO}"
token = userdata.get("GH_TOKEN")
if not os.path.exists("/content/repo"):
    !git clone -q https://x-access-token:{{token}}@github.com/{{REPO}}.git /content/repo
else:
    !git -C /content/repo pull -q
!git -C /content/repo log -1 --oneline
"""),
        code("""
# 4. Среда: те же версии, на которых всё проверено локально (hw1/requirements-colab.txt).
# torch ставится, только если в Colab версия другая; проверка CUDA — в отдельном процессе.
import subprocess, sys
REQ = "/content/repo/hw1/requirements-colab.txt"
def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
want = next(l.split("==")[1] for l in open(REQ) if l.startswith("torch=="))
have = sh(f"{sys.executable} -c 'import torch; print(torch.__version__.partition(chr(43))[0])'")
if have != want:
    print(f"torch {have} → {want}")
    !pip install -q torch=={want}
    ok = sh(f"{sys.executable} -c 'import torch; print(torch.cuda.is_available())'")
    if ok != "True":   # драйвер VM старее CUDA колеса по умолчанию → колесо под CUDA 12.8
        print("CUDA недоступна с колесом по умолчанию → cu128")
        !pip install -q --force-reinstall torch=={want} --index-url https://download.pytorch.org/whl/cu128
!pip install -q -r {REQ}
print(sh(f"{sys.executable} -c 'import torch, diffusers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), diffusers.__version__)'"))
sys.path.insert(0, "/content/repo/hw1/src")
"""),
        code(f"""
# 5. Кэш картинок/латентов (K аугментированных копий) — один раз здесь, ДО фоновых процессов
from common.config import get_config
from train import prepare_cache
import torch
RUNS = {runs!r}
for r in RUNS:
    prepare_cache(get_config(r))
torch.cuda.empty_cache()
"""),
        code("""
# 6. Запуск обучения: по фоновому процессу на конфиг (логи — на Drive)
import subprocess, os, json, time
LOGS = "/content/drive/MyDrive/modernml-weights/hw1/logs"
os.makedirs(LOGS, exist_ok=True)
OVERRIDES = {   # финальные LR/ширины после сетки на прокси: {"A_latent": ["lr=...", "model_kwargs={...}"]}
}
COMMON = ["batch_size=0", f"gpu_mem_fraction={0.95 / len(RUNS):.3f}"]   # авто-батч под свою долю GPU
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
    for old in ("colab_run_1.ipynb", "colab_run_2.ipynb", "colab_exp_B.ipynb", "colab_exp_C.ipynb"):
        if os.path.exists(os.path.join(HERE, old)):
            os.remove(os.path.join(HERE, old))
    for i, runs in RUNS.items():
        p = os.path.join(HERE, f"colab_exp_{i}.ipynb")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(notebook(i, runs), f, ensure_ascii=False, indent=1)
        print("written", p)
