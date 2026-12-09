import torch
import torch.nn as nn


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Discriminator(nn.Module):
    def __init__(
            self,
            nc: int = 3,  # количество каналов
            ndf: int = 32  # число фильтров дискриминатора
    ):
        super().__init__()

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=True),
                # LeakyReLU, чтобы градиенты не занулялись и сеть лучше обучалась
                nn.LeakyReLU(negative_slope=0.2, inplace=True),  # negative_slope * x, если x < 0
            )

        self.layers = nn.Sequential(
            block(nc, ndf),             # 256x256 -> 128x128
            block(ndf, ndf * 2),        # 128x128 -> 64x64
            block(ndf * 2, ndf * 4),    #   64x64 -> 32x32
            block(ndf * 4, ndf * 8),    #   32x32 -> 16x16
            block(ndf * 8, ndf * 16),   #   16x16 -> 8x8
            block(ndf * 16, ndf * 32),  #     8x8 -> 4x4
            nn.Conv2d(ndf * 32, 1, kernel_size=4, stride=1, padding=0, bias=True),  # 4x4 -> 1x1
            nn.Flatten(),  # -> (N, 1)
        )

    def forward(self, x):
        return self.layers(x)


class Generator(nn.Module):
    def __init__(
            self,
            nc: int = 3,  # количество каналов
            nz: int = 128,  # размерность шума
            ngf: int = 32  # число фильтров генератора
    ):
        super().__init__()

        def block(in_c, out_c, kernel_size=4, stride=2, padding=1):
            return nn.Sequential(
                nn.ConvTranspose2d(in_c, out_c, kernel_size, stride, padding, bias=False),  # bias не нужен — BatchNorm сразу вычитает среднее
                nn.BatchNorm2d(out_c),  # на этапе обучения нормирует значения относительно среднего значения и СКО по батчу, после обучения используются статистики, полученные во время обучения
                # ReLU, чтобы у сети была возможность выключать некоторые признаки, дабы строить выраженную картину 
                nn.ReLU(inplace=True),  # max(0, x), inplace=True — изменяет входные данные, а не создаёт новый тензор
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

 
def add_spectral_norm(m):
    """Нормализует веса относительно наибольшего спектрального числа, чтобы ограничить константу Липшица в слое. Это делает отступы hinge-loss осмысленными и стабилизирует обучение. Применять после инициализации весов"""
    if isinstance(m, nn.Conv2d):
        nn.utils.parametrizations.spectral_norm(m)


def weights_init(m):
    """
    Инициализирует веса слоя, как в DCGAN (Radford et al., 2015). Применяется через `model.apply`.

    Свёртки: веса из N(0, 0.02), смещения нулевые.
    BatchNorm: масштаб из N(1, 0.02) — около единицы, чтобы на старте нормализация почти не искажала сигнал.

    Parameters
    ----------
    m : nn.Module
        Слой модели.
    """
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def create_models(
        nc: int = 3,
        nz: int = 128,
        ndf: int = 32,
        ngf: int = 32,
        lr_D: float = 4e-4,
        lr_G: float = 1e-4
):
    """
    Создаёт дискриминатор, генератор и их оптимизаторы.

    Spectral norm только в D: он ограничивает его константу Липшица, а в G стабилизацию даёт BatchNorm.

    Parameters
    ----------
    nc : int, optional
        Количество каналов картинки. По умолчанию 3.
    nz : int, optional
        Размерность шума. По умолчанию 128.
    ndf, ngf : int, optional
        Базовое число фильтров D и G. По умолчанию 32.
    lr_D, lr_G : float, optional
        Шаги обучения D и G. По умолчанию 4e-4 и 1e-4.

    Returns
    -------
    D, G : nn.Module
        Дискриминатор и генератор на `device`.
    opt_D, opt_G : torch.optim.Adam
        Оптимизаторы с betas=(0.0, 0.9).

    Notes
    -----
    beta_1 = 0, как в SN-GAN (Miyato et al., 2018): цель у G и D постоянно смещается,
    и импульс тянул бы шаг в устаревшем направлении.
    """
    D =Discriminator(nc=nc, ndf=ndf).to(device)
    D.apply(weights_init)
    D.apply(add_spectral_norm)
    G = Generator(nc=nc, nz=nz, ngf=ngf).to(device)
    G.apply(weights_init)

    # Параметры оптимизаторов:
    # У дискриминатора шаг больше, чтобы он мог быстрее адаптироваться к изменениям генератора (TTUR — Two Time-Scale Update Rule)
    # Поскольку модели обучаются параллельно, градиенты с предыдущих шагов быстро становятся неактуальными.
    # beta_1 — коэффициент усреднения градиента. Влияет на значимость предыдущих градиентов при выборе направления
    # beta_2 — коэффициент усреднения квадрата градиента. Влияет на значимость предыдущих градиентов при выборе масштаба нормировки
    opt_D = torch.optim.Adam(D.parameters(), lr=lr_D, betas=(0.0, 0.9))
    opt_G = torch.optim.Adam(G.parameters(), lr=lr_G, betas=(0.0, 0.9))

    return D, G, opt_D, opt_G