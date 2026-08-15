# SN-DCGAN PyTorch

DCGAN со спектральной нормализацией дискриминатора (Spectral Normalization) для генерации изображений лиц 256x256.

## Архитектура

- **Discriminator** — свёрточная сеть с `LeakyReLU`, веса свёрточных слоёв нормализованы через `spectral_norm` (ограничивает константу Липшица, делает hinge-loss осмысленным и стабилизирует обучение).
- **Generator** — сеть из `ConvTranspose2d` + `BatchNorm2d` + `ReLU`, вход — шум `nz`-мерности, выход — изображение `256x256` в диапазоне `[-1, 1]` (`Tanh`).
- **Loss** — hinge loss.
- **Оптимизация** — Adam с разными learning rate для генератора и дискриминатора (TTUR — Two Time-Scale Update Rule).

## Структура проекта

```
sn-dcgan-pytorch/
├── src/                    # обучение
│   ├── config.py           # гиперпараметры (для default_config=False)
│   ├── data.py              # предобработка данных и DataLoader
│   ├── models.py            # Discriminator, Generator, create_models
│   ├── paths.py              # пути проекта
│   ├── train.py               # цикл обучения, чекпоинты
│   └── export_weights.py       # выгрузка весов генератора для инференса
├── inference/                # инференс (изолирован от src, см. ниже)
│   └── generate.py
├── data/
│   ├── raw/                  # исходные изображения
│   ├── cache/                # закэшированные обработанные изображения (.pt)
│   └── processed/            # готовый тензор датасета
├── checkpoints/              # чекпоинты обучения (latest_checkpoint.pt — через Git LFS)
├── samples/                  # сэмплы генератора по эпохам
├── pipeline.ipynb              # ноутбук: подготовка данных → обучение → экспорт → генерация
├── requirements.in / requirements.txt   # зависимости (pip)
└── environment.yml / environment-cuda.yml  # зависимости (conda, CPU / GPU)
```

> `inference/generate.py` содержит собственную копию класса `Generator`, независимую от `src/models.py` — сделано намеренно, чтобы инференс не тянул за собой обучающие зависимости и не ломался при изменениях в `src`.

## Установка окружения

Выбрать один из вариантов.

**venv + pip:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**conda (CPU):**
```powershell
conda env create -f environment.yml
conda activate sn-dcgan-pytorch
```

**conda (GPU/CUDA):**
```powershell
conda env create -f environment-cuda.yml
conda activate sn-dcgan-pytorch-cuda
```

### Git LFS

Актуальный чекпоинт (`checkpoints/latest_checkpoint.pt`, обучен на 2000 эпох) хранится через [Git LFS](https://git-lfs.com/) — обычный git его не потянет за раз. Перед клонированием репозитория нужно установить Git LFS:
```powershell
git lfs install
git clone <url>
```
Если репозиторий уже склонирован обычным `git clone` (без LFS) — файл чекпоинта будет текстовым указателем вместо реальных весов. Подтянуть содержимое:
```powershell
git lfs pull
```

## Подготовка данных

1. Положить исходные изображения в `data/raw/`.
2. Обработать и закэшировать (кроп по центру до квадрата, ресайз до `image_size`, BGR → RGB):
   ```python
   from src.data import preprocess_and_cache
   preprocess_and_cache()
   ```
3. Упаковать кэш в единый тензор датасета:
   ```python
   from src.data import pack_cache_to_tensor
   pack_cache_to_tensor(name='flickr_faces_40k')
   ```
   Итоговый путь к тензору задаётся в `src/paths.py` (`PROCESSED_DATA_PATH`).

## Обучение

```python
from src.data import create_dataloader
from src.train import train_cicle

train_dl = create_dataloader(batch_size=160)
train_cicle(
    train_dl=train_dl,
    num_epochs=2000,
    load_checkpoint=True,   # False — обучение с нуля
    default_config=True,    # False — гиперпараметры берутся из src/config.py
    do_checkpoints=True,
)
```

Либо запустить как модуль:
```powershell
python -m src.train
```

Во время обучения:
- каждый эпоха сохраняет чекпоинт в `checkpoints/latest_checkpoint.pt` и бэкапы в `checkpoints/history/` (не более `num_checkpoints` штук);
- в `samples/` сохраняются картинки, сгенерированные из фиксированного шума, — удобно следить за прогрессом.

История лоссов:
```python
from src.train import show_loss_history
show_loss_history()
```

## Экспорт весов для инференса

```python
from src.export_weights import export_weights
export_weights(name='generator.pt')
```
Сохраняет только веса и гиперпараметры генератора (`inference/weights/generator.pt`), без дискриминатора и состояния оптимизаторов.

## Генерация изображений

```python
from inference.generate import create_generator, generate_images

G = create_generator(name='generator.pt')
generate_images(G, num_images=32, show_images=True, save_dir_name='batch_1')
```
Сохранённые изображения попадают в `inference/images/<save_dir_name>/`.
