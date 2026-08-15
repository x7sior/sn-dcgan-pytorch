import os
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.utils as vutils
from tqdm.auto import tqdm
import matplotlib.pyplot as plt


from .models import create_models
from .paths import LATEST_CHECKPOINT_PATH, CHECKPOINT_HISTORY_DIR, SAMPLES_DIR


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def hinge_loss_D(d_real, d_fake):
    return nn.functional.relu(1.0 - d_real).mean() + nn.functional.relu(1.0 + d_fake).mean()


def hinge_loss_G(d_fake):
    return -d_fake.mean()


def train_step(
        D,
        G,
        opt_D,
        opt_G,
        real,
        device,
        n_critic: int = 1,
        nz: int = 128):
    real = real.to(device)
    bs = real.size(0)  # batch size

    # Дискриминатор
    for _ in range(n_critic):
        z = torch.randn(bs, nz, 1, 1, device=device)
        with torch.no_grad():
            fake = G(z)
        loss_D = hinge_loss_D(D(real), D(fake))
        opt_D.zero_grad(set_to_none=True)
        loss_D.backward()
        opt_D.step()

    # Генератор
    z = torch.randn(bs, nz, 1, 1, device=device)
    loss_G = hinge_loss_G(D(G(z)))
    opt_G.zero_grad(set_to_none=True)
    loss_G.backward()
    opt_G.step()

    return loss_D.item(), loss_G.item()


def checkpoint_backup(num_checkpoints: int = 3):
    """Создаёт бэкап последнего чекпоинта и удаляет слишком старые"""
    try:
        latest_checkpoint = torch.load(LATEST_CHECKPOINT_PATH, map_location='cpu', weights_only=True)
    except Exception as e:
        raise ValueError(f"Файл {LATEST_CHECKPOINT_PATH} повреждён: {e}") from e
    
    errors = []
    os.makedirs(CHECKPOINT_HISTORY_DIR, exist_ok=True)
    files = sorted(os.listdir(CHECKPOINT_HISTORY_DIR), key=lambda x: int(x.split('_')[-1].split('.')[0]), reverse=True)

    for file in files:
        try:
            torch.load(os.path.join(CHECKPOINT_HISTORY_DIR, file), map_location='cpu', weights_only=True)
        except Exception as e:
            errors.append((file, str(e)))

    if files:
        if latest_checkpoint['epoch'] <= int(files[0].split('_')[-1].split('.')[0]):
            raise ValueError("Текущий чекпоинт не новее последнего бэкапа")
    
    torch.save(latest_checkpoint, os.path.join(CHECKPOINT_HISTORY_DIR, f'checkpoint_{latest_checkpoint["epoch"]}.pt'))

    if errors:
        raise ValueError(f"Новый бэкап сохранён, но среди старых файлов содержатся поврежденные файлы: {errors}")

    if len(files) >= num_checkpoints:
        os.remove(os.path.join(CHECKPOINT_HISTORY_DIR, files[-1]))


def train_cicle(
        train_dl,
        num_epochs: int = 1,
        load_checkpoint: bool = False,
        default_config: bool = True,
        do_checkpoints: bool = True
):
    """
    Производит цикл обучения.

    Parameters
    ----------
    num_epochs : int, optional
        Количество эпох обучения. По умолчанию 1.
    load_checkpoint : bool, optional
        Загружать ли модель из последнего чекпоинта, иначе обучать с нуля. По умолчанию False.
    default_config : bool, optional
        Использовать ли значения гиперпараметров по умолчанию, иначе читать из файла `config.py`. По умолчанию True.
    do_checkpoints : bool, optional
        Сохранять ли чекпоинт. По умолчанию True.
    """
    if default_config:
        lr_D=4e-4
        lr_G=1e-4
        n_critic=1
        num_checkpoints = 3
    else:
        from .config import lr_D, lr_G, n_critic, num_checkpoints

    if load_checkpoint:
        checkpoint = torch.load(LATEST_CHECKPOINT_PATH, map_location=device, weights_only=True)
        nc = checkpoint['nc']
        nz = checkpoint['nz']
        ngf = checkpoint['ngf']
        ndf = checkpoint['ndf']

        D, G, opt_D, opt_G = create_models(nc=nc, nz=nz, ndf=ndf, ngf=ngf, lr_D=lr_D, lr_G=lr_G)

        D.load_state_dict(checkpoint['D_state_dict'])
        G.load_state_dict(checkpoint['G_state_dict'])

        opt_D.load_state_dict(checkpoint['opt_D_state_dict'])
        opt_G.load_state_dict(checkpoint['opt_G_state_dict'])

        # load_state_dict восстанавливает lr из чекпоинта, поэтому переустанавливаем его вручную
        for param_group in opt_D.param_groups:
            param_group['lr'] = lr_D
        for param_group in opt_G.param_groups:
            param_group['lr'] = lr_G

        history_loss_D = checkpoint['history_loss_D']
        history_loss_G = checkpoint['history_loss_G']
        fixed_noise = checkpoint['fixed_noise']
    else:
        if default_config:
            nc = 3
            nz = 128
            ndf = 32
            ngf = 32
        else:
            from .config import nc, nz, ngf, ndf

        D, G, opt_D, opt_G = create_models(nc=nc, nz=nz, ndf=ndf, ngf=ngf, lr_D=lr_D, lr_G=lr_G)
        history_loss_D = []
        history_loss_G = []
        fixed_noise = torch.randn(32, 128, 1, 1, device=device)

    D.train()
    G.train()

    if len(history_loss_D) < num_epochs:
        for epoch in tqdm(range(len(history_loss_D) + 1, num_epochs + 1)):
            epoch_loss_D = []
            epoch_loss_G = []

            t_start = time.time()
            for real in train_dl:
                loss_D, loss_G = train_step(D, G, opt_D, opt_G, real, device=device, n_critic=n_critic, nz=nz)
                epoch_loss_D.append(loss_D)
                epoch_loss_G.append(loss_G)

            if torch.cuda.is_available():
                torch.cuda.synchronize()  # без этого замеры времени врут — CUDA асинхронна
                print(
                    f"alloc {torch.cuda.memory_allocated()/1e9:.2f} GB | "
                    f"reserved {torch.cuda.memory_reserved()/1e9:.2f} GB | "
                    f"epoch_time {(time.time() - t_start):.1f}s"
                )
            else:
                print(f"epoch_time {(time.time() - t_start):.1f}s")

            history_loss_D.append(float(np.mean(epoch_loss_D)))
            history_loss_G.append(float(np.mean(epoch_loss_G)))

            if do_checkpoints:
                # Сохранение состояния
                torch.save({
                    'epoch': epoch,
                    'nc': nc,
                    'nz': nz,
                    'ndf': ndf,
                    'ngf': ngf,
                    'D_state_dict': D.state_dict(),
                    'G_state_dict': G.state_dict(),
                    'opt_D_state_dict': opt_D.state_dict(),
                    'opt_G_state_dict': opt_G.state_dict(),
                    "history_loss_D": history_loss_D,
                    "history_loss_G": history_loss_G,
                    "fixed_noise": fixed_noise
                }, f'{LATEST_CHECKPOINT_PATH}.tmp')

                os.replace(f'{LATEST_CHECKPOINT_PATH}.tmp', LATEST_CHECKPOINT_PATH)
                checkpoint_backup(num_checkpoints=num_checkpoints)

                # Сохранение картинок
                G.eval()
                with torch.inference_mode():
                    fake = G(fixed_noise)
                os.makedirs(SAMPLES_DIR, exist_ok=True)
                vutils.save_image(fake, os.path.join(SAMPLES_DIR, f'epoch_{epoch}.png'), normalize=True)
                G.train()
                del fake

            print(f"[{epoch}/{num_epochs}] Loss_D: {history_loss_D[-1]:.4f} Loss_G: {history_loss_G[-1]:.4f}")


def show_loss_history():
    """Отрисовывает график истории лосс-функций"""
    checkpoint = torch.load(LATEST_CHECKPOINT_PATH, map_location='cpu', weights_only=True)
    history_loss_G = checkpoint['history_loss_G']
    history_loss_D = checkpoint['history_loss_D']

    plt.Figure()
    plt.plot(range(len(history_loss_G)), history_loss_G, color="red", label='Generator_loss')
    plt.plot(range(len(history_loss_D)), history_loss_D, color="blue", label='Discriminator_loss')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    from .data import create_dataloader

    train_dl = create_dataloader(batch_size=160)
    train_cicle(
        train_dl=train_dl,
        num_epochs=2000,
        load_checkpoint=True,
        default_config=True,
        do_checkpoints=True
    )