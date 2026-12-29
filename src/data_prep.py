"""Split the raw dataset into train/val/test and apply CLAHE + resize.

Expected raw layout (e.g. Kaggle "Tuberculosis (TB) Chest X-ray Database"):
    data/raw/Normal/*.png
    data/raw/Tuberculosis/*.png
Folder names are matched case-insensitively ("normal", "tuberculosis" or "tb").

Usage:  python -m src.data_prep --raw data/raw
"""
import argparse
import shutil
from pathlib import Path

import cv2
from sklearn.model_selection import train_test_split

from config import CLASS_NAMES, DATA_DIR, RAW_DIR, SEED, SPLIT
from src.utils import IMG_EXTS, preprocess_xray, read_xray

ALIASES = {"normal": "Normal", "tuberculosis": "Tuberculosis", "tb": "Tuberculosis"}


def find_class_dirs(raw):
    found = {}
    for d in Path(raw).rglob("*"):
        if d.is_dir() and d.name.lower() in ALIASES:
            found.setdefault(ALIASES[d.name.lower()], d)
    missing = set(CLASS_NAMES) - set(found)
    if missing:
        raise SystemExit(f"Could not find class folder(s) {missing} under {raw}")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW_DIR))
    ap.add_argument("--out", default=str(DATA_DIR))
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)

    paths, labels = [], []
    for cls, d in find_class_dirs(args.raw).items():
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
        paths += files
        labels += [cls] * len(files)
        print(f"{cls:13s}: {len(files)} images  ({d})")

    train_r, val_r, test_r = SPLIT
    x_train, x_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=val_r + test_r, stratify=labels, random_state=SEED)
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=test_r / (val_r + test_r), stratify=y_tmp, random_state=SEED)

    skipped = 0
    for split, xs, ys in [("train", x_train, y_train), ("val", x_val, y_val), ("test", x_test, y_test)]:
        for p, y in zip(xs, ys):
            dst = out / split / y / (p.stem + ".png")
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                rgb = preprocess_xray(read_xray(p))
            except ValueError:
                skipped += 1
                continue
            cv2.imwrite(str(dst), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        counts = {c: sum(1 for y in ys if y == c) for c in CLASS_NAMES}
        print(f"{split:5s}: {len(xs)} images {counts}")
    if skipped:
        print(f"Skipped {skipped} unreadable files")
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
