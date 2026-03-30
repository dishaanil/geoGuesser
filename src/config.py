# src/config.py
import os
from pathlib import Path

PROJECT_NAME = "geoGuesser"
SCRATCH = os.environ.get("SCRATCH")
PROJECT_ROOT = Path(SCRATCH) / PROJECT_NAME
#if SCRATCH:
#    PROJECT_ROOT = Path(SCRATCH) / PROJECT_NAME
#else:
#    PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "kaggle_dataset"
TRAIN_CSV = DATA_DIR / "train_ground_truth.csv"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"
TRAIN_IMG_DIR = DATA_DIR / "train_images"
TEST_IMG_DIR = DATA_DIR / "test_images"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Task ----
NUM_STATES = 50

# ---- Image sizes ----
# Train/val size (you asked for 288)
IMG_SIZE = 294
# Multi-scale inference (TTA)
TTA_SCALES = (266, 294)

# ---- Training ----
BATCH_SIZE = 8          # 288 is heavier; start safe. Try 10/12 if VRAM allows.
NUM_EPOCHS = 40

WEIGHT_DECAY = 1e-4
LAMBDA_REG = 0.1

# Backbone options: dinov2_vitl14 / dinov2_vitb14
BACKBONE = "dinov2_vitl14"
UNFREEZE_LAST_K = 8

# Two-LR setup
LR_BACKBONE = 1e-5
LR_HEAD = 1e-4

# Warmup (needs a small train.py patch below)
WARMUP_EPOCHS = 2
MIN_LR_SCALE = 0.05   # cosine min LR = base_lr * MIN_LR_SCALE

# ---- Model head ----
HIDDEN_DIM = 512
DROPOUT = 0.3

# ---- DataLoader perf ----
NUM_WORKERS = 8
PREFETCH_FACTOR = 4
PERSISTENT_WORKERS = True

# ---- AMP ----
AMP = True

SEED = 42
DEVICE = "cuda"
