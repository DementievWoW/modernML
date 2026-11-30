# 🤖 Инфраструктура — сделано с помощью ИИ (Claude), проверено и принято автором.
"""Живой вывод фоновых экспериментов в основном блокноте.

╔══════════════════════════════════════════════════════════════════════════════╗
║  Сделано с помощью ИИ (Claude, Anthropic) — служебная инфраструктура,        ║
║  к решению ДЗ (модель / DDPM / MeanFlow) не относится.                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

Схема: каждый Colab-блокнот — отдельная VM, общая у них только Google Drive.
  * В блокноте эксперимента:   from common.live import publish; publish("A_latent")
    → всё, что печатается в ячейках (print, tqdm, логи train), дублируется в
      MyDrive/modernml-weights/hw1/logs/A_latent.log.
  * В основном блокноте:       from common.live import live_view; live_view(["A_latent", "B_latent"])
    → ячейка СРАЗУ завершается (ядро свободно, можно работать дальше), а фоновый
      поток раз в `every` секунд дочитывает новые строки и дописывает их в виджет
      этой ячейки (по вкладке на эксперимент + строка статуса).
Ограничение: Drive между разными VM синхронизируется с задержкой (обычно секунды —
десятки секунд), поэтому это «почти живой» вывод, а не мгновенный.
"""
from __future__ import annotations

import io
import os
import sys
import threading
import time

from .config import in_colab


def logs_dir() -> str:
    if in_colab():
        return "/content/drive/MyDrive/modernml-weights/hw1/logs"
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "runs", "logs"))


# ───────────────────────── сторона эксперимента ─────────────────────────

class _Tee(io.TextIOBase):
    def __init__(self, orig, f):
        self.orig, self.f = orig, f
        self._last_sync = 0.0

    def write(self, s):
        self.orig.write(s)
        self.f.write(s)
        now = time.time()
        if now - self._last_sync > 5:          # не дёргать Drive на каждую строку
            self.flush()
            self._last_sync = now
        return len(s)

    def flush(self):
        self.orig.flush()
        self.f.flush()
        try:
            os.fsync(self.f.fileno())
        except OSError:
            pass


def publish(name: str) -> str:
    """Дублировать stdout/stderr этого блокнота в logs/<name>.log (повторный вызов безопасен)."""
    os.makedirs(logs_dir(), exist_ok=True)
    path = os.path.join(logs_dir(), f"{name}.log")
    if isinstance(sys.stdout, _Tee):
        return path
    f = open(path, "a", buffering=1, encoding="utf-8")
    f.write(f"\n===== publish {name} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    sys.stdout = _Tee(sys.stdout, f)
    sys.stderr = _Tee(sys.stderr, f)
    print(f"[live] вывод дублируется в {path}")
    return path


# ───────────────────────── сторона основного блокнота ─────────────────────────

_viewers: list["_Viewer"] = []


class _Viewer:
    def __init__(self, names, every, max_lines):
        import ipywidgets as w
        self.names, self.every, self.max_lines = list(names), every, max_lines
        self.offsets = {n: 0 for n in self.names}
        self.buf = {n: [] for n in self.names}
        self.outs = {n: w.Output(layout=w.Layout(max_height="320px", overflow="auto",
                                                 border="1px solid #ddd")) for n in self.names}
        self.status = w.HTML()
        tabs = w.Tab(children=[self.outs[n] for n in self.names])
        for i, n in enumerate(self.names):
            tabs.set_title(i, n)
        self.stop_btn = w.Button(description="Остановить просмотр", button_style="warning")
        self.stop_btn.on_click(lambda _: self.stop())
        self.widget = w.VBox([w.HBox([self.status, self.stop_btn]), tabs])
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _read_new(self, n) -> str:
        path = os.path.join(logs_dir(), f"{n}.log")
        if not os.path.exists(path):
            return ""
        size = os.path.getsize(path)
        if size < self.offsets[n]:            # файл пересоздан
            self.offsets[n] = 0
        if size == self.offsets[n]:
            return ""
        with open(path, "r", encoding="utf-8", errors="replace") as f:   # открывать заново: свежие данные Drive
            f.seek(self.offsets[n])
            chunk = f.read()
            self.offsets[n] = f.tell()
        return chunk

    def _loop(self):
        while not self._stop.is_set():
            parts = []
            for n in self.names:
                chunk = self._read_new(n)
                if chunk:
                    # tqdm пишет \r — оставляем последнее состояние строки
                    lines = [ln.split("\r")[-1] for ln in chunk.splitlines()]
                    self.buf[n] = (self.buf[n] + lines)[-self.max_lines:]
                    self.outs[n].clear_output(wait=True)
                    self.outs[n].append_stdout("\n".join(self.buf[n]) + "\n")
                last = self.buf[n][-1][:90] if self.buf[n] else "нет вывода"
                parts.append(f"<b>{n}</b>: <code>{last}</code>")
            self.status.value = (f"<small>обновлено {time.strftime('%H:%M:%S')} "
                                 f"(каждые {self.every} с)</small><br>" + "<br>".join(parts))
            self._stop.wait(self.every)

    def stop(self):
        self._stop.set()
        self.status.value += "<br><b>просмотр остановлен</b>"


def live_view(names: list[str], every: int = 20, max_lines: int = 300):
    """Показать живой вывод экспериментов; ячейка возвращается сразу, обновляет фоновый поток."""
    from IPython.display import display
    for v in _viewers:                        # перезапуск ячейки — старые потоки гасим
        v.stop()
    _viewers.clear()
    v = _Viewer(names, every, max_lines)
    display(v.widget)
    v.thread.start()
    _viewers.append(v)
    return v
