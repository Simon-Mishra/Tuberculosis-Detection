"""Evaluate the trained model on the held-out test set.

Writes results/metrics.json, confusion_matrix.png and roc_curve.png.
Usage:  python -m src.evaluate
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from config import CLASS_NAMES, MODEL_PATH, RESULTS_DIR, THRESHOLD
from src.train import make_dataset


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    model = tf.keras.models.load_model(MODEL_PATH)
    test_ds = make_dataset("test")  # not shuffled -> labels line up with predictions

    y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds]).astype(int)
    y_prob = model.predict(test_ds, verbose=0).ravel()
    y_pred = (y_prob >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    youden = float(thr[np.argmax(tpr - fpr)])

    metrics = {
        "threshold": THRESHOLD,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall_sensitivity": recall_score(y_true, y_pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "suggested_threshold_youden": youden,
    }
    metrics = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
               for k, v in metrics.items()}
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))
    print(json.dumps(metrics, indent=2))

    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=CLASS_NAMES).plot(cmap="Blues")
    plt.title("Confusion matrix (test set)")
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.close()

    plt.plot(fpr, tpr, label=f"DenseNet121 (AUC = {metrics['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate (sensitivity)")
    plt.title("ROC curve (test set)"); plt.legend()
    plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
