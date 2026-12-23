"""Shared MobileNetV2 model construction and prediction helpers."""

from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "activity_model.keras"
CLASS_NAMES = ("Standing", "Walking")
IMAGE_SIZE = (224, 224)


def build_model() -> tf.keras.Model:
    """Build a MobileNetV2 binary classifier expecting RGB pixels in [0, 255]."""
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    x = augmentation(inputs)
    # Equivalent to MobileNetV2 preprocess_input: map [0, 255] pixels to [-1, 1].
    x = tf.keras.layers.Rescaling(
        1.0 / 127.5, offset=-1, name="mobilenet_preprocessing"
    )(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid", name="walking_probability"
    )(x)
    model = tf.keras.Model(inputs, outputs, name="human_activity_classifier")
    return model


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-3) -> None:
    """Compile the binary classifier with the project's standard objective."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )


def load_activity_model(model_path: Path = MODEL_PATH) -> tf.keras.Model:
    """Load a saved classifier or report actionable setup guidance."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Add the dataset images and run `python src/train.py` first."
        )
    try:
        return tf.keras.models.load_model(model_path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load model file {model_path}. Train or save a valid "
            "activity_model.keras model first."
        ) from exc


def predict_activity(
    model: tf.keras.Model, rgb_batch: np.ndarray, threshold: float = 0.5
) -> Tuple[str, float, float]:
    """Return label, label confidence, and raw Walking probability."""
    walking_probability = float(
        np.asarray(model.predict(rgb_batch, verbose=0)).reshape(-1)[0]
    )
    is_walking = walking_probability >= threshold
    label = CLASS_NAMES[1] if is_walking else CLASS_NAMES[0]
    confidence = walking_probability if is_walking else 1.0 - walking_probability
    return label, confidence, walking_probability
