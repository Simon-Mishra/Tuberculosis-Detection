"""Image helpers shared by data prep, training, inference and the web app.

Kept free of TensorFlow so it can be used (and tested) on its own.
"""
from pathlib import Path

import cv2
import numpy as np

from config import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_xray(source):
    """Read an X-ray as a grayscale uint8 array from a path or raw bytes."""
    if isinstance(source, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(str(Path(source)), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not read the image. Upload a valid PNG/JPG chest X-ray.")
    return img


def apply_clahe(gray, clip=2.0, grid=(8, 8)):
    """Contrast Limited Adaptive Histogram Equalization – sharpens lung texture."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(gray)


def preprocess_xray(gray):
    """CLAHE -> resize -> 3-channel RGB uint8 (what the CNN sees before normalization)."""
    gray = apply_clahe(gray)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def normalize(rgb):
    """uint8 RGB -> float32 ImageNet-normalized array (same math as the training pipeline)."""
    x = rgb.astype("float32") / 255.0
    return (x - np.array(IMAGENET_MEAN, "float32")) / np.array(IMAGENET_STD, "float32")


def overlay_heatmap(rgb, heatmap, alpha=0.4):
    """Blend a [0,1] Grad-CAM heatmap over the RGB X-ray. Returns RGB uint8."""
    heat = cv2.resize(heatmap.astype("float32"), (rgb.shape[1], rgb.shape[0]))
    heat = np.uint8(255 * np.clip(heat, 0, 1))
    color = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1 - alpha, color, alpha, 0)


def risk_level(prob):
    """Map TB probability to a screening category."""
    if prob < 0.30:
        return "Low"
    if prob < 0.70:
        return "Indeterminate - further tests advised"
    return "High"


def to_png_bytes(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()
