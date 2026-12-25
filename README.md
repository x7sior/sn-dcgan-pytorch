# SN-DCGAN PyTorch

DCGAN со спектральной нормализацией дискриминатора для генерации лиц 256×256.

![Случайные лица, сгенерированные итоговой моделью](assets/samples.png)

*Случайная выборка, без отбора: G_ema, эпоха 3940.*

**FID 26.1** — G_ema, 10k сгенерированных картинок против статистик всего датасета.

## Модель и обучение

- **Generator** — `ConvTranspose2d` + `BatchNorm2d` + `ReLU`, шум 128 → изображение 256×256, выход `Tanh`.
- **Discriminator** — `Conv2d` + `LeakyReLU(0.2)`, спектральная нормализация всех свёрток.
- **Loss** — hinge.
- **Оптимизация** — Adam, β = (0, 0.9); TTUR (lr D в 4 раза выше lr G) и несколько шагов D на шаг G.
- **EMA весов генератора** — для инференса берутся сглаженные веса.
- **FID** во время обучения каждые `fid_every` эпох, для G и G_ema.

Итоговые гиперпараметры ([src/config.py](src/config.py)):

| Параметр | Значение |
|---|---|
| lr D / G | 8e-5 / 2e-5 |
| шагов D на шаг G (`n_critic`) | 4 |
| batch | 128 |
| EMA decay | 0.999 |
| `nz` / `ngf` / `ndf` | 128 / 32 / 32 |
| аугментация | горизонтальное отражение, p = 0.5 |
| эпох | 3940 |

Датасет — 40k изображений из [FFHQ](https://github.com/NVlabs/ffhq-dataset) (CC BY-NC-SA 4.0), кроп по центру и ресайз до 256×256.

## Генерация

1. Окружение (Python 3.12), любой из вариантов:
   ```bash
   pip install -r requirements.txt
   conda env create -f environment.yml        # CPU
   conda env create -f environment-cuda.yml   # GPU
   ```
2. Скачать `generator.pt` из [Releases](https://github.com/x7sior/sn-dcgan-pytorch/releases/latest) в `inference/weights/`.
3. Сгенерировать:
   ```python
   from inference.generate import create_generator, generate_images

   G = create_generator()  # inference/weights/generator.pt
   generate_images(G, num_images=16, show_images=True, save_dir_name='batch_1')  # -> inference/images/batch_1/
   ```

`inference/` не импортирует ничего из `src/`: у него своя копия `Generator`, чтобы инференс не тянул обучающий код.

## Запуск в Docker

Сервис на FastAPI генерирует лица по HTTP-запросу. Образ собран на CPU-сборке PyTorch, GPU не нужен. В образ попадает только `inference/` с весами, обучающий код и данные туда не входят.

**Готовый образ:**
```bash
docker run --rm -p 8000:8000 ghcr.io/x7sior/sn-dcgan:1.0
```

**Или собрать самостоятельно:**
1. Скачать `generator.pt` из [Releases](https://github.com/x7sior/sn-dcgan-pytorch/releases/latest) в `inference/weights/`.
2. Собрать образ и запустить:
   ```bash
   docker build -t sn-dcgan .
   docker run --rm -p 8000:8000 sn-dcgan
   ```

После запуска открыть `http://localhost:8000/docs` или `http://localhost:8000/generate?n=16&seed=27`.

| Запрос | Ответ |
|---|---|
| `GET /generate?n=1..16&seed=<int>` | PNG-сетка из `n` лиц; одинаковые `n` и `seed` дают одинаковую картинку |
| `GET /health` | `{"status": "ok", "device": "cpu"}` |
| `GET /docs` | интерактивная документация (Swagger UI) |

**Скорость** на CPU Intel Core i5-10300H через Docker Desktop на Windows, 20 запросов подряд. Время всего запроса: генерация, кодирование в PNG и передача.

| `n` | медиана | на изображение |
|---|---|---|
| 1 | 81 мс | 81 мс |
| 16 | 0,88 с | 55 мс |

## Обучение

Весь цикл собран в [pipeline.ipynb](pipeline.ipynb).

**Данные.** Положить изображения в `data/raw/`, затем:
```python
from src.data import preprocess_and_cache, pack_cache_to_tensor

preprocess_and_cache()             # кроп, ресайз, кэш в data/cache/
pack_cache_to_tensor(name='pack')  # единый uint8-тензор data/processed/pack.pt
```
Имя тензора должно совпадать с `PROCESSED_DATA_PATH` в [src/paths.py](src/paths.py).

**Запуск.**
```python
from src.data import create_dataloader
from src.train import train_cycle

train_dl = create_dataloader(batch_size=128)
train_cycle(train_dl, num_epochs=4000, load_checkpoint=True, default_config=False)
```
- `num_epochs` — целевое общее число эпох, а не сколько добавить к чекпоинту.
- `default_config=False` — гиперпараметры из `src/config.py`; `True` — встроенные базовые значения (FID выключен).
- Каждую эпоху сохраняются чекпоинт `checkpoints/latest_checkpoint.pt`, последние `num_checkpoints` бэкапов в `checkpoints/history/` и сэмплы из фиксированного шума в `samples/` и `samples/ema/`.

То же из консоли: `python -m src.train`.

**Графики:** `show_loss_history()` и `show_fid_history()` из `src.train`.

**FID вручную:**
```python
from src.fid import evaluate_checkpoint

evaluate_checkpoint()                                          # последний чекпоинт
evaluate_checkpoint('checkpoints/history/checkpoint_3940.pt')  # бэкап
```
Статистики датасета считаются один раз и кэшируются в `data/processed/fid_stats_<имя тензора>.npz`. Если содержимое датасета поменялось при том же имени — `compute_real_stats(force=True)`. Сравнивать можно только замеры с одинаковым `n_samples`.

**Экспорт для инференса:** `export_weights()` из `src.export_weights` сохраняет в `inference/weights/generator.pt` EMA-веса и гиперпараметры генератора, без дискриминатора и оптимизаторов.

## Структура

```
src/
  config.py               гиперпараметры (default_config=False)
  data.py                 препроцессинг, кэш, DataLoader
  models.py               Generator, Discriminator, create_models
  train.py                цикл обучения, EMA, чекпоинты, графики
  fid.py                  FID: InceptionV3, статистики, замер чекпоинта
  export_weights.py       экспорт генератора для инференса
  paths.py                пути проекта
inference/
  generate.py             загрузка весов и генерация
  app.py                  FastAPI-сервис
  requirements.txt        зависимости сервиса
  requirements-torch.txt  CPU-сборка PyTorch для образа
assets/                   картинки для README
pipeline.ipynb            данные -> обучение -> FID -> экспорт -> генерация
Dockerfile                образ сервиса инференса
.dockerignore             что не отправлять в сборку
```

## Ограничения

- FID вышел на плато около 26. Вероятно, упирается в ёмкость моделей: `ngf = ndf = 32`.
- G_ema копирует статистики BatchNorm из G, а не пересчитывает их под свои веса, поэтому FID G_ema может быть немного завышен.
