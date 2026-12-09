"""Подсчёт FID (Fréchet Inception Distance) — объективная метрика качества генерации.

FID сравнивает распределения признаков InceptionV3 (2048-мерный пул-слой) у реальных и сгенерированных картинок:
чем меньше, тем ближе генерация к датасету. Абсолютное значение зависит от числа сэмплов
(на 10k оно заметно выше, чем на 50k), поэтому сравнивать можно только замеры с одинаковым n_samples.

Идея: каждое из двух облаков признаков (реальные / сгенерированные) приближается многомерным гауссианом
N(mu, sigma), и между двумя гауссианами считается расстояние Фреше:
    - ||mu1 - mu2||² — насколько сдвинуты «центры» распределений (средняя картинка);
    - Tr(...) по ковариациям — насколько отличается разброс и его форма (разнообразие, mode collapse).
"""
import os
import time

import numpy as np
import torch
from tqdm.auto import tqdm
from scipy import linalg
from pytorch_fid.inception import InceptionV3

from .paths import FID_STATS_REAL_PATH, PROCESSED_DATA_PATH, LATEST_CHECKPOINT_PATH


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_inception = None  # загружается один раз (при первом вызове скачиваются веса ~100 МБ)


def get_inception():
    """
    Возвращает InceptionV3 для подсчёта FID.

    Ленивый синглтон: сеть создаётся при первом обращении и дальше переиспользуется.

    Returns
    -------
    InceptionV3
        Сеть в режиме eval, отдающая 2048-мерные признаки финального avg-pool.
    """
    global _inception
    if _inception is None:
        # Индекс блока, на выходе которого 2048-мерный вектор после финального avg-pool —
        # именно эти признаки используются в стандартном FID
        block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
        _inception = InceptionV3([block_idx]).to(device).eval()
    return _inception


@torch.no_grad()
def _activations(images_01):
    """
    Извлекает признаки InceptionV3 для батча картинок.

    Ресайз до 299x299 и нормализация делаются внутри InceptionV3.

    Parameters
    ----------
    images_01 : torch.Tensor
        Картинки (N, 3, H, W), float в [0, 1], на device.

    Returns
    -------
    np.ndarray
        Признаки (N, 2048), float64.
    """
    # Модель возвращает список выходов — по одному на каждый запрошенный блок; блок у нас один
    feats = get_inception()(images_01)[0]  # (N, 2048, 1, 1)
    # Убираем пространственные оси 1x1 -> (N, 2048).
    # float64 — потому что дальше ковариация 2048x2048 и матричный корень, там float32 не хватает точности
    return feats.squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float64)


def _stats(acts):
    """
    Считает параметры гауссиана по признакам.

    Parameters
    ----------
    acts : np.ndarray
        Признаки (N, 2048).

    Returns
    -------
    mu : np.ndarray
        Среднее (2048,).
    sigma : np.ndarray
        Ковариация (2048, 2048).
    """
    # rowvar=False: строки — сэмплы, столбцы — признаки
    return np.mean(acts, axis=0), np.cov(acts, rowvar=False)


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6):
    """
    Считает расстояние Фреше между двумя гауссианами.

    d² = ||mu1 - mu2||² + Tr(sigma1 + sigma2 - 2·sqrt(sigma1·sigma2))

    Parameters
    ----------
    mu1, mu2 : np.ndarray
        Средние (2048,).
    sigma1, sigma2 : np.ndarray
        Ковариации (2048, 2048).
    eps : float, optional
        Сдвиг диагонали, если произведение ковариаций почти вырождено. По умолчанию 1e-6.

    Returns
    -------
    float
        Значение FID.

    Raises
    ------
    ValueError
        Если в матричном корне значимая мнимая часть.

    Notes
    -----
    Своя реализация вместо pytorch_fid.fid_score.calculate_frechet_distance: та передаёт в scipy.linalg.sqrtm
    аргумент disp, который удалён в scipy 1.18 (TypeError). Формула и обработка вырожденных случаев те же.
    """
    diff = mu1 - mu2

    def _sqrtm(a):
        res = linalg.sqrtm(a)
        return res[0] if isinstance(res, tuple) else res  # старые scipy могли вернуть (sqrtm, errest)

    # Матричный квадратный корень из произведения ковариаций.
    # Считаем именно sqrt(sigma1·sigma2), а не sqrt(sigma1)·sqrt(sigma2) — в общем случае это разные вещи
    covmean = _sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        # Произведение ковариаций почти вырождено (например, сэмплов меньше 2048 или признаки линейно зависимы) —
        # сдвигаем диагональ на eps, чтобы матрицы стали положительно определёнными
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = _sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # sigma1·sigma2 несимметрична, поэтому sqrtm может вернуть комплексную матрицу
    # с крошечной мнимой частью — это погрешность вычислений, её можно отбросить.
    # Если же мнимая часть заметная — что-то не так со статистиками, лучше упасть, чем вернуть мусор
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"Значимая мнимая часть в sqrtm: {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real

    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def compute_real_stats(images_uint8=None, batch_size: int = 100, force: bool = False):
    """
    Возвращает статистики (mu, sigma) реального датасета.

    Считаются один раз по всему датасету и кешируются на диск (`FID_STATS_REAL_PATH`).

    Parameters
    ----------
    images_uint8 : torch.Tensor or None, optional
        Датасет (N, 3, H, W), uint8. Если None — грузится `PROCESSED_DATA_PATH`. По умолчанию None.
    batch_size : int, optional
        Размер батча при прогоне через InceptionV3. По умолчанию 100.
    force : bool, optional
        Пересчитать, даже если кеш есть (нужно при смене датасета). По умолчанию False.

    Returns
    -------
    mu : np.ndarray
        Среднее признаков (2048,).
    sigma : np.ndarray
        Ковариация признаков (2048, 2048).
    """
    # Кеш не знает, по какому датасету он посчитан, — при смене данных нужен force=True
    if FID_STATS_REAL_PATH.exists() and not force:
        data = np.load(FID_STATS_REAL_PATH)
        return data['mu'], data['sigma']

    if images_uint8 is None:
        images_uint8 = torch.load(PROCESSED_DATA_PATH, weights_only=True)

    acts = []
    for i in tqdm(range(0, images_uint8.size(0), batch_size), desc='FID: реальные'):
        batch = images_uint8[i:i + batch_size].to(device).float() / 255.0  # uint8 [0, 255] -> float [0, 1]
        acts.append(_activations(batch))
    mu, sigma = _stats(np.concatenate(acts))

    os.makedirs(FID_STATS_REAL_PATH.parent, exist_ok=True)
    np.savez(FID_STATS_REAL_PATH, mu=mu, sigma=sigma)
    return mu, sigma


@torch.no_grad()
def compute_fid(G, nz: int = 128, n_samples: int = 10000, batch_size: int = 100, real_stats=None, seed: int = 0):
    """
    Считает FID генератора относительно реального датасета.

    Шум генерируется с фиксированным seed, чтобы замеры на разных эпохах отличались только весами G.
    Режим G (train/eval) восстанавливается после подсчёта.

    Parameters
    ----------
    G : nn.Module
        Генератор с выходом в [-1, 1].
    nz : int, optional
        Размерность шума. По умолчанию 128.
    n_samples : int, optional
        Число сгенерированных картинок. Сравнивать можно только замеры с одинаковым значением. По умолчанию 10000.
    batch_size : int, optional
        Размер батча генерации. По умолчанию 100.
    real_stats : tuple of np.ndarray or None, optional
        Готовые (mu, sigma) датасета. Если None — берутся из `compute_real_stats`. По умолчанию None.
    seed : int, optional
        Seed шума. По умолчанию 0.

    Returns
    -------
    float
        Значение FID.
    """
    mu_r, sigma_r = real_stats if real_stats is not None else compute_real_stats()

    was_training = G.training
    # eval(): BatchNorm генератора использует накопленные running-статистики, а не статистики текущего батча
    G.eval()
    try:
        # Отдельный генератор случайных чисел — не сбивает глобальный RNG, которым пользуется обучение
        rng = torch.Generator(device=device).manual_seed(seed)
        acts = []
        for i in range(0, n_samples, batch_size):
            bs = min(batch_size, n_samples - i)
            z = torch.randn(bs, nz, 1, 1, device=device, generator=rng)
            fake = (G(z) + 1.0) / 2.0  # выход tanh [-1, 1] -> [0, 1], как ожидает Inception
            acts.append(_activations(fake.clamp(0.0, 1.0)))  # clamp — страховка от выхода за границы из-за погрешностей
    finally:
        G.train(was_training)

    mu_f, sigma_f = _stats(np.concatenate(acts))
    return float(calculate_frechet_distance(mu_r, sigma_r, mu_f, sigma_f))


def evaluate_generators(G, G_ema=None, nz: int = 128, n_samples: int = 10000, real_stats=None, verbose: bool = True):
    """
    Считает FID генератора и, если передан, его EMA-копии.

    Общая точка входа: её вызывают и цикл обучения, и `evaluate_checkpoint`.

    Parameters
    ----------
    G : nn.Module
        Генератор.
    G_ema : nn.Module or None, optional
        EMA-копия генератора. Если None — считается только G. По умолчанию None.
    nz : int, optional
        Размерность шума. По умолчанию 128.
    n_samples : int, optional
        Число сгенерированных картинок. По умолчанию 10000.
    real_stats : tuple of np.ndarray or None, optional
        Готовые (mu, sigma) датасета. Если None — берутся из `compute_real_stats`. По умолчанию None.
    verbose : bool, optional
        Печатать ли строку с результатом и временем подсчёта. По умолчанию True.

    Returns
    -------
    dict
        {'n_samples', 'fid_G'} и 'fid_G_ema', если передан G_ema.
    """
    t_start = time.time()
    if real_stats is None:
        real_stats = compute_real_stats()

    result = {'n_samples': n_samples, 'fid_G': compute_fid(G, nz=nz, n_samples=n_samples, real_stats=real_stats)}
    if G_ema is not None:
        result['fid_G_ema'] = compute_fid(G_ema, nz=nz, n_samples=n_samples, real_stats=real_stats)

    if verbose:
        line = f"FID (n={n_samples}): G {result['fid_G']:.2f}"
        if G_ema is not None:
            line += f" | G_ema {result['fid_G_ema']:.2f}"
        print(f"{line} | {(time.time() - t_start):.1f}s")
    return result


def evaluate_checkpoint(checkpoint_path=LATEST_CHECKPOINT_PATH, n_samples: int = 10000, verbose: bool = True):
    """
    Считает FID генератора и его EMA-копии из чекпоинта. Для ручного замера из ноутбука.

    Parameters
    ----------
    checkpoint_path : str or Path, optional
        Путь к чекпоинту, например к бэкапу. По умолчанию `LATEST_CHECKPOINT_PATH`.
    n_samples : int, optional
        Число сгенерированных картинок. По умолчанию 10000.
    verbose : bool, optional
        Печатать ли эпоху чекпоинта и результат. По умолчанию True.

    Returns
    -------
    dict
        {'epoch', 'n_samples', 'fid_G'} и 'fid_G_ema', если в чекпоинте есть EMA-веса.
    """
    from .models import Generator

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    nz = checkpoint['nz']

    def load_generator(state_dict):
        G =Generator(nc=checkpoint['nc'], nz=nz, ngf=checkpoint['ngf']).to(device)
        G.load_state_dict(state_dict)
        return G

    G = load_generator(checkpoint['G_state_dict'])
    # В старых чекпоинтах EMA нет
    G_ema = load_generator(checkpoint['G_ema_state_dict']) if 'G_ema_state_dict' in checkpoint else None

    if verbose:
        print(f"Чекпоинт эпохи {checkpoint['epoch']}")
    return {'epoch': checkpoint['epoch'], **evaluate_generators(G, G_ema, nz=nz, n_samples=n_samples, verbose=verbose)}
