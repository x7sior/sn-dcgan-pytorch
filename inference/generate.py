"""
Генерация картинок обученным генератором. Не зависит от src/ — достаточно этого файла и весов.

Веса кладутся в inference/weights/ через `src.export_weights`.

Examples
--------
>>> G = create_generator('generator.pt')
>>> generate_images(G, num_images=16, show_images=True, save_dir_name='run_1')
"""
import os

import torch
import torch.nn as nn
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from pathlib import Path


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INFERENCE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = INFERENCE_DIR / 'weights'
IMAGES_DIR = INFERENCE_DIR / 'images'


class Generator(nn.Module):
    """Копия Generator из src/models.py (архитектура должна совпадать); пояснения к слоям — там."""
    def __init__(
            self,
            nc: int = 3,  # количество каналов
            nz: int = 128,  # размерность шума
            ngf: int = 32  # число фильтров генератора
    ):
        super().__init__()

        def block(in_c, out_c, kernel_size=4, stride=2, padding=1):
            return nn.Sequential(
                nn.ConvTranspose2d(in_c, out_c, kernel_size, stride, padding, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.layers = nn.Sequential(
            block(nz, ngf * 32, stride=1, padding=0),  #   1x1 -> 4x4
            block(ngf * 32, ngf * 16),                 #   4x4 -> 8x8
            block(ngf * 16, ngf * 8),                  #   8x8 -> 16x16
            block(ngf * 8,  ngf * 4),                  # 16x16 -> 32x32
            block(ngf * 4,  ngf * 2),                  # 32x32 -> 64x64
            block(ngf * 2,  ngf),                      # 64x64 -> 128x128
            nn.ConvTranspose2d(ngf, nc, kernel_size=4, stride=2, padding=1, bias=True),  # 128 -> 256
            nn.Tanh(),  # выход в [-1, 1]
        )

    def forward(self, z):
        # z: (N, nz, 1, 1)
        return self.layers(z)


def create_generator(name: str = 'generator.pt'):
    """Создаёт и возвращает генератор"""
    weights_path = os.path.join(WEIGHTS_DIR, name)
    generator = torch.load(weights_path, map_location='cpu', weights_only=True)
    G = Generator(nc=generator['nc'], nz=generator['nz'], ngf=generator['ngf']).to(device)
    G.load_state_dict(generator['state_dict'])
    G.nz = generator['nz']  # Generator сам nz не хранит, а generate_images нужна размерность шума
    G.eval()
    return G


def generate_images(
        model: Generator,
        num_images: int = 32,
        show_images: bool = False,
        save_dir_name: str | None = None
):
    """
    Генерирует изображения.

    Parameters
    ----------
    model : Generator
        Генератор, созданный в `create_generator`.
    num_images : int, optional
        Количество сгенерированных изображений. По умолчанию 32.
    show_images : bool, optional
        Отрисовывать ли результат. По умолчанию False.
    save_dir_name : str or None, optional
        Название папки для сохранения изображений. Если пустое или None — изображения не сохраняются. По умолчанию None.
    """
    model.eval()
    noise = torch.randn(num_images, model.nz, 1, 1, device=device)
    with torch.inference_mode():
        images = model(noise).cpu()

    if show_images:
        grid = vutils.make_grid(images, nrow=8, normalize=True)
        plt.figure(figsize=(16, 8))
        plt.imshow(grid.permute(1, 2, 0))
        plt.axis('off')

    if save_dir_name:
        save_path = os.path.join(IMAGES_DIR, save_dir_name)
        os.makedirs(save_path, exist_ok=True)
        for i in range(num_images):
            vutils.save_image(images[i], os.path.join(save_path, f"{i}.png"), normalize=True)