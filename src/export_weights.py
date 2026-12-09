import os

import torch

from .paths import LATEST_CHECKPOINT_PATH, INFERENCE_DIR

def export_weights(name: str = 'generator.pt'):
    """Выделяет из чекпоинта только веса и гиперпараметры генератора для дальнейшего инференса"""
    checkpoint = torch.load(LATEST_CHECKPOINT_PATH, map_location='cpu', weights_only=True)
    os.makedirs(INFERENCE_DIR, exist_ok=True)
    export_path = os.path.join(INFERENCE_DIR, name)
    # EMA-веса дают более чистые картинки; в старых чекпоинтах их нет — берём обычные
    state_dict = checkpoint.get('G_ema_state_dict', checkpoint['G_state_dict'])
    torch.save({'epoch': checkpoint['epoch'], 'nc': checkpoint['nc'], 'nz': checkpoint['nz'], 'ngf': checkpoint['ngf'], 'ndf': checkpoint['ndf'], 'state_dict': state_dict}, export_path)


if __name__ == '__main__':
    export_weights(name='generator.pt')