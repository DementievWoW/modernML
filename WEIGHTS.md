# Веса и чекпоинты

Веса в git не хранятся (см. `.gitignore`). Они лежат на Google Drive в папке с доступом «по ссылке».

| ДЗ | Запуск | Что | Ссылка |
|---|---|---|---|
| hw1 | A (base: μP + DDPM + MeanFlow) | EMA-веса, чекпоинт | — |
| hw1 | B (A + Muon) | EMA-веса, чекпоинт | — |
| hw1 | C (B + QK-norm + REPA) | EMA-веса, чекпоинт | — |

Скачать по ссылке (в Colab или локально):

```python
# pip install gdown
import gdown
gdown.download(url="<ссылка на файл>", output="model.safetensors", fuzzy=True)
# или целую папку:
gdown.download_folder(url="<ссылка на папку>", output="weights/")
```
