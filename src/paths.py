from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

CHECKPOINTS_DIR = ROOT_DIR / 'checkpoints'
LATEST_CHECKPOINT_PATH = CHECKPOINTS_DIR / 'latest_checkpoint.pt'
CHECKPOINT_HISTORY_DIR = CHECKPOINTS_DIR / 'history'  # несколько последних бэкапов, см. checkpoint_backup
SAMPLES_DIR = ROOT_DIR / 'samples'  # картинки из фиксированного шума на каждой эпохе
INFERENCE_DIR = ROOT_DIR / 'inference' / 'weights'  # куда export_weights кладёт веса генератора

DATA_DIR = ROOT_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
CACHE_DATA_DIR = DATA_DIR / 'cache'  # уже обрезанные и уменьшенные картинки, по .pt на файл
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

# Датасет для обучения и FID. Чтобы переключиться на другой набор — поменяйте имя здесь:
# от него зависит и имя кеша FID-статистик, так что старый кеш не подхватится по ошибке.
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / 'pack.pt'
FID_STATS_REAL_PATH = PROCESSED_DATA_DIR / f'fid_stats_{PROCESSED_DATA_PATH.stem}.npz'  # кеш статистик Inception для реального датасета
