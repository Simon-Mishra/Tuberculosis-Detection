"""Central configuration for the TB detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Data
RAW_DIR = ROOT / "data" / "raw"            # downloaded dataset (class sub-folders)
DATA_DIR = ROOT / "data" / "processed"     # train/val/test after data_prep.py
CLASS_NAMES = ["Normal", "Tuberculosis"]   # index 0 = Normal, 1 = TB
SPLIT = (0.70, 0.15, 0.15)                 # train / val / test
SEED = 42

# Image + model
IMG_SIZE = 224
BATCH_SIZE = 32
LAST_CONV_LAYER = "relu"                   # final activation of DenseNet121 (used by Grad-CAM)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Training
EPOCHS_HEAD = 10        # phase 1: train only the new classifier head
EPOCHS_FINETUNE = 15    # phase 2: fine-tune the top of DenseNet121
LR_HEAD = 1e-3
LR_FINETUNE = 1e-5
UNFREEZE_LAST = 120     # number of DenseNet layers to unfreeze in phase 2

# Outputs
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "tb_densenet121.keras"
RESULTS_DIR = ROOT / "results"

# Decision
THRESHOLD = 0.5         # probability above this => "Tuberculosis"
