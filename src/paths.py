from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent  # корневая папка

CHECKPOINTS_DIR = ROOT_DIR / 'checkpoints'  # папка с чекпоинтами
LATEST_CHECKPOINT_PATH = CHECKPOINTS_DIR / 'latest_checkpoint.pt'  # путь последнего чекнпоинта
CHECKPOINT_HISTORY_DIR = CHECKPOINTS_DIR / 'history'  # папка, которая хранит несколько последних чекпоинтов
SAMPLES_DIR = ROOT_DIR / 'samples'  # папка с изображениями, сгенерированного из фиксированного шума на каждой эпохе
INFERENCE_DIR = ROOT_DIR / 'inference' / 'weights'  # папка для инференса

DATA_DIR = ROOT_DIR / 'data'  # общая папка с данными
RAW_DATA_DIR = DATA_DIR / 'raw'  # папка с сырыми данными
CACHE_DATA_DIR = DATA_DIR / 'cache'  # папка с обработанными и закешированными данными
PROCESSED_DATA_DIR = DATA_DIR / 'processed'  # папка с готовыми наборами данных
# |-----|
# |Важно|
# V-----V
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / 'pack.pt'  # путь к используемому готовому набору данных
