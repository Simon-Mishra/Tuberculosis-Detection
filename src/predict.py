"""Predict TB on one chest X-ray from the command line.

Usage:  python -m src.predict path/to/xray.png --out gradcam.png
"""
import argparse
from pathlib import Path

from src.inference import TBPredictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="gradcam.png", help="where to save the Grad-CAM overlay")
    args = ap.parse_args()

    r = TBPredictor().predict(args.image)
    Path(args.out).write_bytes(r["gradcam_png"])
    print(f"Prediction     : {r['label']}")
    print(f"TB probability : {r['tb_probability']:.2%}")
    print(f"Risk level     : {r['risk']}")
    print(f"Grad-CAM saved : {args.out}")


if __name__ == "__main__":
    main()
