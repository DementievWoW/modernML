# HW1 — Latent Diffusion Model

Пометка для преподавателя MIPT: этот README сгенерирован ИИ (Claude) по состоянию репозитория; числа — из `runs/*/metrics.jsonl` и записей в `docs/ADR.md`.

Сдача с опозданием. Основной файл — [`hw1_solution.ipynb`](hw1_solution.ipynb): весь код лежит в нём в ячейках `%%writefile` и совпадает с `src/`.

## Статус

| Часть | Где код | Статус |
|---|---|---|
| 1. DDPM в пикселях | [`ddpm.py`](src/objectives/ddpm.py), [`baseline_unet.py`](src/models/baseline_unet.py) (UNet), [`mine.py`](src/models/mine.py) (своя DiT + muP), [`train.py`](src/train.py) | сделано: `R_pixel`, `A_pixel` |
| 2. Латентная диффузия | [`latents.py`](src/latents.py), [`meanflow.py`](src/objectives/meanflow.py), [`presets.json`](src/presets.json) | `latents.py` готов, `R_latent` проходит debug; полное обучение не проведено; `meanflow.py` пока заглушка |
| 3. Сравнение scheduler'ов | ячейка в [`hw1_solution.ipynb`](hw1_solution.ipynb) | не сделано |
| Доп. часть | ячейка в [`hw1_solution.ipynb`](hw1_solution.ipynb) | эксперименты идут отдельно |

## Результаты части 1

val — ε-MSE с весами min-SNR-γ=5 на отложенных 5 % данных, EMA-веса; меньше — лучше. Один сид.

| Запуск | Модель | Параметры | Лучший val |
|---|---|---|---|
| `R_pixel` | UNet (diffusers) | 28.5 млн | **0.011502** |
| `A_pixel` | своя DiT + muP | 32.5 млн | 0.011840 |

`A_pixel` обучалась с LR в ~16 раз ниже оптимума; сравнивать архитектуры по этим двум прогонам нельзя. Подробности и честные сравнения — в блокноте и [`docs/ADR.md`](docs/ADR.md).

## Структура

- [`hw1_solution.ipynb`](hw1_solution.ipynb) — решение (код + результаты)
- [`src/train.py`](src/train.py) — точка входа: `python src/train.py --config R_pixel [--debug]`
- [`src/presets.json`](src/presets.json) — конфиги запусков R/A/B/C × pixel/latent
- [`src/common/`](src/common) — конфиг, данные, аугментации, EMA, оптимизаторы, логи, просмотр результатов
- [`src/models/`](src/models) — `baseline_unet.py` (UNet), `mine.py` (DiT + muP)
- [`src/objectives/`](src/objectives) — `ddpm.py`, `meanflow.py`
- [`src/latents.py`](src/latents.py) — VAE-кодирование и декодирование
- [`colab/`](colab) — блокноты-запускалки: одно обучение на одной A100
- [`docs/ADR.md`](docs/ADR.md) — журнал решений
- [`requirements-colab.txt`](requirements-colab.txt) — зависимости для Colab

## Запуск

Локально, быстрый прогон (минуты): `python src/train.py --config R_pixel --debug`.

Полное обучение — на Colab A100: открыть `colab/colab_exp_<имя>.ipynb`, «Выполнить всё». Запускалка клонирует публичный репозиторий, обучение пишет логи и веса на Google Drive (`modernml-weights/hw1/`).

Основные настройки: батч 64, LR 2·10⁻⁴·√(64/128), ранняя остановка по val (20 проверок без улучшения).

## Веса

В git не хранятся. Ссылки — в [`../WEIGHTS.md`](../WEIGHTS.md).

## VAE

`stabilityai/sd-vae-ft-mse` вместо VAE из ТЗ (тот же энкодер, дообученный декодер). Std латентов 0.85, RMSE реконструкции 0.107.

## Использование ИИ

- Автор: модель, DDPM, MeanFlow, `latents.py`.
- ИИ (Claude): инфраструктура (данные, цикл обучения, логи, запуск в Colab), ревью кода автора, код части 3 и дополнительной части. Такой код помечен в файлах первой строкой «Пометка для преподавателя MIPT: эта часть кода сгенерирована ИИ».
- Подробно — в последнем разделе блокнота.
