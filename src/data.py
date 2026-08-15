import os

import torch
import cv2
from tqdm.auto import tqdm

from .paths import RAW_DATA_DIR, CACHE_DATA_DIR, PROCESSED_DATA_DIR, PROCESSED_DATA_PATH

from .config import image_size


VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def center_square_crop(img):
    """Обрезает по центру до квадрата"""
    h, w = img.shape[:2]
    if h == w:
        return img
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    return img[top:top + side, left:left + side]


def preprocess_and_cache():
    """Декодирует все изображения, преобразует и сохраняет в виде uint8-тензоров (C, H, W), RGB."""
    os.makedirs(CACHE_DATA_DIR, exist_ok=True)
    idx, skipped = 0, 0
    for filename in tqdm(sorted(os.listdir(RAW_DATA_DIR))):
        if not filename.lower().endswith(VALID_EXT):
            continue

        img = cv2.imread(os.path.join(RAW_DATA_DIR, filename))  # BGR, (H, W, 3)
        if img is None:  # битый файл
            skipped += 1
            continue
        else:
            idx += 1

        img = center_square_crop(img)
        img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous()  # (C, H, W), uint8
        torch.save(img, f'{CACHE_DATA_DIR}/{filename.rsplit(".", 1)[0]}.pt')

    if skipped:
        print(f"Пропущено нечитаемых файлов: {skipped}")
    if idx:
        print(f"Закэшировано картинок: {idx}")


def pack_cache_to_tensor(name: str = 'pack', n_files=None):
    """Собирает кеш преобразованных изображений в один uint8-тензор (N, C, H, W), RGB."""
    if n_files is None:
        n_files = len(os.listdir(CACHE_DATA_DIR))
    images = torch.empty(n_files, 3, image_size, image_size, dtype=torch.uint8)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    idx, skipped = 0, 0
    for filename in tqdm(sorted(os.listdir(CACHE_DATA_DIR))):
        if idx >= n_files:
            break
        if not filename.lower().endswith('.pt'):
            continue

        try:
            img = torch.load(os.path.join(CACHE_DATA_DIR, filename), weights_only=True)
        except Exception:
            skipped += 1
            continue

        images[idx] = img
        idx += 1

    torch.save(images[:idx], f'{PROCESSED_DATA_DIR}/{name}.pt')

    if skipped:
        print(f"Пропущено нечитаемых файлов: {skipped}")
    print(f"Упаковано в тензор: {idx} из запрошенных {n_files}")


class CustomDataset(torch.utils.data.Dataset):
    """Хранит uint8, а hflip и перевод в [-1, 1] делает на лету в __getitem__."""
    def __init__(self, images_uint8, hflip_p: float = 0.5):
        self.images = images_uint8
        self.hflip_p = hflip_p

    def __len__(self):
        return self.images.size(0)

    def __getitem__(self, idx):
        img = self.images[idx]                       # (C, H, W), uint8
        if torch.rand(1).item() < self.hflip_p:
            img = torch.flip(img, dims=[2])          # отражение по ширине
        img = img.float() / 127.5 - 1.0              # uint8 [0,255] -> [-1, 1]
        return img       


def create_dataloader(batch_size: int = 160):
    """Создаёт и возвращает загрузчик данных"""
    images_uint8 = torch.load(PROCESSED_DATA_PATH, weights_only=True)
    train_ds = CustomDataset(images_uint8, hflip_p=0.5)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    return train_dl


if __name__ == '__main__':
    preprocess_and_cache()
    pack_cache_to_tensor(name='pack')