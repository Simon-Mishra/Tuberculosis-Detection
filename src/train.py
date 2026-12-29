"""Train a DenseNet121 transfer-learning model for TB vs Normal chest X-rays.

Phase 1: freeze DenseNet121 (ImageNet weights), train the new head.
Phase 2: unfreeze the top layers and fine-tune with a small learning rate.

Usage:  python -m src.train
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers

from config import (BATCH_SIZE, CLASS_NAMES, DATA_DIR, EPOCHS_FINETUNE, EPOCHS_HEAD,
                    IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, LR_FINETUNE, LR_HEAD,
                    MODEL_DIR, MODEL_PATH, RESULTS_DIR, SEED, UNFREEZE_LAST)

AUTOTUNE = tf.data.AUTOTUNE
MEAN = tf.constant(IMAGENET_MEAN)
STD = tf.constant(IMAGENET_STD)


def normalize(x, y):
    return (x / 255.0 - MEAN) / STD, y


def make_dataset(split, training=False):
    ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / split, labels="inferred", label_mode="binary", class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=training, seed=SEED)
    if training:
        augment = tf.keras.Sequential([
            layers.RandomRotation(0.03),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomContrast(0.10),
        ])
        ds = ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.map(normalize, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


def class_weights():
    counts = [len(list((DATA_DIR / "train" / c).glob("*.png"))) for c in CLASS_NAMES]
    total = sum(counts)
    w = {i: total / (len(counts) * n) for i, n in enumerate(counts)}
    print("Train counts:", dict(zip(CLASS_NAMES, counts)), "class weights:", w)
    return w


def build_model():
    """Flat functional model (no nested sub-model) so Grad-CAM can reach the last conv layer."""
    base = tf.keras.applications.DenseNet121(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(0.4, name="dropout")(x)
    out = layers.Dense(1, activation="sigmoid", name="tb_probability")(x)
    return tf.keras.Model(base.input, out, name="tb_densenet121"), base


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")])


def callbacks(best_so_far=None):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_auc", mode="max", save_best_only=True,
            initial_value_threshold=best_so_far),
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2,
                                             min_lr=1e-7),
    ]


def plot_history(hist):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key in zip(axes, ["loss", "accuracy", "auc"]):
        ax.plot(hist[key], label="train")
        ax.plot(hist["val_" + key], label="val")
        ax.axvline(EPOCHS_HEAD - 0.5, color="grey", ls="--", lw=1)
        ax.set_title(key.upper()); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_curves.png", dpi=150)


def main():
    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True); RESULTS_DIR.mkdir(exist_ok=True)

    train_ds, val_ds = make_dataset("train", training=True), make_dataset("val")
    cw = class_weights()
    model, base = build_model()

    # ---- Phase 1: train the head only
    for layer in base.layers:
        layer.trainable = False
    compile_model(model, LR_HEAD)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD,
                   class_weight=cw, callbacks=callbacks())

    # ---- Phase 2: fine-tune the top of DenseNet121 (BatchNorm stays frozen)
    for layer in base.layers[-UNFREEZE_LAST:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
    compile_model(model, LR_FINETUNE)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD + EPOCHS_FINETUNE,
                   initial_epoch=len(h1.history["loss"]), class_weight=cw,
                   callbacks=callbacks(best_so_far=max(h1.history["val_auc"])))

    hist = {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}
    (RESULTS_DIR / "history.json").write_text(json.dumps(hist, indent=2))
    plot_history(hist)
    print(f"Best model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
