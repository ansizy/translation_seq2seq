from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent

RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"

LOGS_DIR = ROOT_DIR / "logs"

MODELS_DIR = ROOT_DIR / "models"

MAX_SEQ_LENGTH = 128
BATCH_SIZE = 64

DIM_MODEL = 128
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2

HIDDEN_SIZE = 256
LEARNING_RATE = 0.001
EPOCHS = 2