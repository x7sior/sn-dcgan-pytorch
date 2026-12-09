import copy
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

# Hinge-лосс, как в SN-GAN (Miyato et al., 2018) и BigGAN: D штрафуется, только пока
# D(real) < 1 и D(fake) > -1, — уверенно распознанные примеры не тянут градиент.
def hinge_loss_D_real(d_real):
    return nn.functional.relu(1.0 - d_real).mean()

def hinge_loss_D_fake(d_fake):
    return nn.functional.relu(1.0 + d_fake).mean()

def hinge_loss_D(d_real, d_fake):
    return nn.functional.relu(1.0 - d_real).mean() + nn.functional.relu(1.0 + d_fake).mean()


def hinge_loss_G(d_fake):
    # G просто максимизирует оценку D на фейках, без отступа
    return -d_fake.mean()


@torch.no_grad()
def update_ema(G_ema, G, decay: float = 0.999):
    """
    Обновляет экспоненциальное скользящее среднее весов генератора: G_ema = decay * G_ema + (1 - decay) * G.

    Сглаживает колебания весов G вокруг точки равновесия, поэтому сэмплы из G_ema чище.

    Parameters
    ----------
    G_ema : nn.Module
        EMA-копия генератора, обновляется на месте.
    G : nn.Module
        Обучаемый генератор.
    decay : float, optional
        Коэффициент сглаживания. По умолчанию 0.999.

    Notes
    -----
    Буферы (running-статистики BatchNorm) не усредняются, а копируются из G. Это упрощение:
    G_ema в eval-режиме нормирует свои усреднённые веса статистиками, накопленными для весов G.
    Строго правильнее пересчитать статистики BN прогоном G_ema по шуму, но на практике разница мала.
    """
    for p_ema, p in zip(G_ema.parameters(), G.parameters()):
        p_ema.lerp_(p, 1.0 - decay)
    for b_ema, b in zip(G_ema.buffers(), G.buffers()):
        b_ema.copy_(b)


def train_step(
        D,
        G,
        opt_D,
        opt_G,
        real,
        device,
        n_critic: int = 1,
        nz: int = 128,
        G_ema=None,
        ema_decay: float = 0.999):
    """
    Делает один шаг обучения: n_critic шагов дискриминатора, затем один шаг генератора и обновление EMA.

    Parameters
    ----------
    D, G : nn.Module
        Дискриминатор и генератор.
    opt_D, opt_G : torch.optim.Optimizer
        Их оптимизаторы.
    real : torch.Tensor
        Батч реальных картинок (N, C, H, W) в [-1, 1].
    device : torch.device
        Устройство, на котором идёт обучение.
    n_critic : int, optional
        Число шагов D на один шаг G. По умолчанию 1.
    nz : int, optional
        Размерность шума. По умолчанию 128.
    G_ema : nn.Module or None, optional
        EMA-копия генератора. Если None — EMA не обновляется. По умолчанию None.
    ema_decay : float, optional
        Коэффициент EMA. По умолчанию 0.999.

    Returns
    -------
    real_loss_D, fake_loss_D, loss_G : float
        Лоссы D на реальных и на фейках (с последнего из n_critic шагов) и лосс G.
    """
    real = real.to(device)
    bs = real.size(0)  # batch size

    # Дискриминатор
    for _ in range(n_critic):
        z = torch.randn(bs, nz, 1, 1, device=device)
        with torch.no_grad():  # на шаге D граф генератора не нужен
            fake = G(z)

        real_loss_D = hinge_loss_D_real(D(real))
        fake_loss_D = hinge_loss_D_fake(D(fake))
        loss_D = real_loss_D + fake_loss_D
        
        opt_D.zero_grad(set_to_none=True)
        loss_D.backward()
        opt_D.step()

    # Генератор
    z = torch.randn(bs, nz, 1, 1, device=device)
    loss_G = hinge_loss_G(D(G(z)))
    opt_G.zero_grad(set_to_none=True)
    loss_G.backward()
    opt_G.step()

    if G_ema is not None:
        update_ema(G_ema, G, decay=ema_decay)

    return real_loss_D.item(), fake_loss_D.item(), loss_G.item()


def checkpoint_backup(num_checkpoints: int = 3):
    """
    Создаёт бэкап последнего чекпоинта в `CHECKPOINT_HISTORY_DIR` и удаляет самый старый.

    В папке истории должны лежать только файлы вида `checkpoint_{epoch}.pt`:
    эпоха разбирается из имени, посторонний файл уронит сортировку.

    Parameters
    ----------
    num_checkpoints : int, optional
        Сколько бэкапов хранить. По умолчанию 3.

    Raises
    ------
    ValueError
        Если последний чекпоинт не читается или не новее последнего бэкапа — бэкап не сохраняется.
        Если среди старых бэкапов есть повреждённые — новый бэкап уже сохранён, но самый старый не удаляется.
    """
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


def train_cycle(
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
    train_dl : torch.utils.data.DataLoader
        Загрузчик реальных картинок в [-1, 1], см. `create_dataloader`.
    num_epochs : int, optional
        Целевое общее число эпох, а не сколько добавить: если в чекпоинте уже 100 эпох,
        то при num_epochs=100 обучение не запустится. По умолчанию 1.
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
        ema_decay = 0.999
        fid_every = 0
        fid_n_samples = 10000
    else:
        from .config import lr_D, lr_G, n_critic, num_checkpoints, ema_decay, fid_every, fid_n_samples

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

        G_ema = copy.deepcopy(G)
        if 'G_ema_state_dict' in checkpoint:  # в старых чекпоинтах EMA нет — стартуем с копии G
            G_ema.load_state_dict(checkpoint['G_ema_state_dict'])

        history_loss_D = checkpoint['history_loss_D']
        history_loss_G = checkpoint['history_loss_G']
        # В старых чекпоинтах лосс D не разделён на real/fake — для тех эпох заполняем NaN (matplotlib их пропускает)
        n_old = len(history_loss_D)
        history_loss_D_real = checkpoint.get('history_loss_D_real', [float('nan')] * n_old)
        history_loss_D_fake = checkpoint.get('history_loss_D_fake', [float('nan')] * n_old)
        history_fid = checkpoint.get('history_fid', [])  # в старых чекпоинтах истории FID нет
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
        G_ema = copy.deepcopy(G)
        history_loss_D = []
        history_loss_D_real = []
        history_loss_D_fake = []
        history_loss_G = []
        history_fid = []
        fixed_noise = torch.randn(32, nz, 1, 1, device=device)

    G_ema.requires_grad_(False)
    G_ema.eval()  # G_ema не обучается напрямую, только усредняет веса G

    if fid_every > 0:
        from .fid import compute_real_stats, evaluate_generators  # импорт здесь, чтобы pytorch-fid был нужен только при подсчёте FID
        # Статистики реального датасета считаются один раз и кешируются на диск
        real_stats = compute_real_stats(images_uint8=getattr(train_dl.dataset, 'images', None))

    D.train()
    G.train()

    if len(history_loss_G) < num_epochs:
        # Оба бара создаются один раз до первого print: в Jupyter виджет, созданный посреди лога, рвёт вывод на блоки
        epoch_bar = tqdm(range(len(history_loss_G) + 1, num_epochs + 1), desc='эпохи')
        batch_bar = tqdm(total=len(train_dl), desc='батчи', leave=False)

        for epoch in epoch_bar:
            batch_bar.reset()  # переиспользуем тот же бар вместо создания нового на каждую эпоху
            epoch_real_loss_D = []
            epoch_fake_loss_D = []
            epoch_loss_G = []
            t_start = time.time()

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()  # пик считаем отдельно для каждой эпохи
                
            for real in train_dl:
                real_loss_D, fake_loss_D, loss_G = train_step(D, G, opt_D, opt_G, real, device=device, n_critic=n_critic, nz=nz, G_ema=G_ema, ema_decay=ema_decay)
                epoch_real_loss_D.append(real_loss_D)
                epoch_fake_loss_D.append(fake_loss_D)
                epoch_loss_G.append(loss_G)
                batch_bar.update()

            if torch.cuda.is_available():
                torch.cuda.synchronize()  # без этого замеры времени врут — CUDA асинхронна
                print(
                    f"alloc {torch.cuda.memory_allocated()/1e9:.2f} GB | "
                    f"reserved {torch.cuda.memory_reserved()/1e9:.2f} GB | "
                    f"peak_alloc {torch.cuda.max_memory_allocated()/1e9:.2f} GB | "
                    f"peak_reserved {torch.cuda.max_memory_reserved()/1e9:.2f} GB | "
                    f"epoch_time {(time.time() - t_start):.1f}s"
                )
            else:
                print(f"epoch_time {(time.time() - t_start):.1f}s")

            mean_real_loss_D = float(np.mean(epoch_real_loss_D))
            mean_fake_loss_D = float(np.mean(epoch_fake_loss_D))
            history_loss_D_real.append(mean_real_loss_D)
            history_loss_D_fake.append(mean_fake_loss_D)
            history_loss_D.append(mean_real_loss_D + mean_fake_loss_D)
            history_loss_G.append(float(np.mean(epoch_loss_G)))

            print(f"[{epoch}/{num_epochs}] Real_Loss_D: {mean_real_loss_D:.4f} Fake_Loss_D: {mean_fake_loss_D:.4f} Loss_G: {history_loss_G[-1]:.4f}")

            if fid_every > 0 and epoch % fid_every == 0:
                # Ошибка в метрике не должна обрывать обучение и терять эпоху
                try:
                    fid = evaluate_generators(G, G_ema, nz=nz, n_samples=fid_n_samples, real_stats=real_stats)
                    history_fid.append({'epoch': epoch, **fid})
                except Exception as e:
                    print(f"FID не посчитан на эпохе {epoch}: {type(e).__name__}: {e}")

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
                    'G_ema_state_dict': G_ema.state_dict(),
                    'opt_D_state_dict': opt_D.state_dict(),
                    'opt_G_state_dict': opt_G.state_dict(),
                    "history_loss_D": history_loss_D,
                    "history_loss_D_real": history_loss_D_real,
                    "history_loss_D_fake": history_loss_D_fake,
                    "history_loss_G": history_loss_G,
                    "history_fid": history_fid,
                    "fixed_noise": fixed_noise
                }, f'{LATEST_CHECKPOINT_PATH}.tmp')

                os.replace(f'{LATEST_CHECKPOINT_PATH}.tmp', LATEST_CHECKPOINT_PATH)
                checkpoint_backup(num_checkpoints=num_checkpoints)

                # Сохранение картинок
                G.eval()
                with torch.inference_mode():
                    fake = G(fixed_noise)
                    fake_ema = G_ema(fixed_noise)
                os.makedirs(SAMPLES_DIR, exist_ok=True)
                os.makedirs(os.path.join(SAMPLES_DIR, 'ema'), exist_ok=True)
                vutils.save_image(fake, os.path.join(SAMPLES_DIR, f'epoch_{epoch}.png'), normalize=True)
                vutils.save_image(fake_ema, os.path.join(SAMPLES_DIR, 'ema', f'epoch_{epoch}.png'), normalize=True)
                G.train()
                del fake, fake_ema

        batch_bar.close()


def show_loss_history():
    """Отрисовывает график истории лосс-функций"""
    checkpoint = torch.load(LATEST_CHECKPOINT_PATH, map_location='cpu', weights_only=True)
    history_loss_G = checkpoint['history_loss_G']
    history_loss_D = checkpoint['history_loss_D']
    history_loss_D_real = checkpoint.get('history_loss_D_real')
    history_loss_D_fake = checkpoint.get('history_loss_D_fake')

    plt.figure()
    plt.plot(range(len(history_loss_G)), history_loss_G, color="red", label='Generator_loss')
    plt.plot(range(len(history_loss_D)), history_loss_D, color="blue", label='Discriminator_loss')
    if history_loss_D_real is not None:
        plt.plot(range(len(history_loss_D_real)), history_loss_D_real, color="green", label='Discriminator_real_loss')
        plt.plot(range(len(history_loss_D_fake)), history_loss_D_fake, color="orange", label='Discriminator_fake_loss')
    plt.legend()
    plt.show()


def show_fid_history():
    """Отрисовывает график истории FID для G и G_ema"""
    checkpoint = torch.load(LATEST_CHECKPOINT_PATH, map_location='cpu', weights_only=True)
    history_fid = checkpoint.get('history_fid', [])
    if not history_fid:
        print("В чекпоинте нет истории FID — запустите обучение с fid_every > 0")
        return

    epochs = [h['epoch'] for h in history_fid]
    plt.figure()
    plt.plot(epochs, [h['fid_G'] for h in history_fid], marker='o', color="red", label='FID G')
    plt.plot(epochs, [h['fid_G_ema'] for h in history_fid], marker='o', color="green", label='FID G_ema')
    plt.xlabel('epoch')
    plt.ylabel(f"FID (n={history_fid[-1]['n_samples']})")
    plt.legend()
    plt.show()


if __name__ == '__main__':
    from .data import create_dataloader

    train_dl = create_dataloader(batch_size=128)
    train_cycle(
        train_dl=train_dl,
        num_epochs=4000,  # целевое общее число эпох, а не сколько добавить к чекпоинту
        load_checkpoint=True,
        default_config=False,  # гиперпараметры из src/config.py
        do_checkpoints=True
    )