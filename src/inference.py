"""Load the trained model once and run prediction + Grad-CAM on a single X-ray."""
import numpy as np
import tensorflow as tf

from config import CLASS_NAMES, LAST_CONV_LAYER, MODEL_PATH, THRESHOLD
from src.utils import (normalize, overlay_heatmap, preprocess_xray, read_xray, risk_level,
                       to_png_bytes)


def make_gradcam_heatmap(grad_model, x):
    """Grad-CAM for the TB output: which lung regions pushed the score up."""
    with tf.GradientTape() as tape:
        conv_out, pred = grad_model(x, training=False)
        score = pred[:, 0]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    heat = tf.maximum(heat, 0) / (tf.reduce_max(heat) + 1e-8)
    return heat.numpy()


class TBPredictor:
    def __init__(self, model_path=MODEL_PATH):
        self.model = tf.keras.models.load_model(model_path)
        self.grad_model = tf.keras.Model(
            self.model.inputs,
            [self.model.get_layer(LAST_CONV_LAYER).output, self.model.output])

    def predict(self, source):
        """source: file path or image bytes. Returns a result dict with an overlay PNG."""
        rgb = preprocess_xray(read_xray(source))
        x = normalize(rgb)[np.newaxis]
        prob = float(self.model.predict(x, verbose=0)[0, 0])
        heat = make_gradcam_heatmap(self.grad_model, tf.convert_to_tensor(x))
        return {
            "label": CLASS_NAMES[int(prob >= THRESHOLD)],
            "tb_probability": round(prob, 4),
            "risk": risk_level(prob),
            "processed_png": to_png_bytes(rgb),
            "gradcam_png": to_png_bytes(overlay_heatmap(rgb, heat)),
        }
