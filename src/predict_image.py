"""Predict Standing or Walking from one image."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from model import IMAGE_SIZE, load_activity_model, predict_activity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_path", type=Path, help="Path to an image file.")
    parser.add_argument(
        "--model", type=Path, default=None, help="Optional path to a saved .keras model."
    )
    args = parser.parse_args()

    if not args.image_path.is_file():
        parser.exit(1, f"Image file not found: {args.image_path}\n")

    try:
        model = load_activity_model(args.model) if args.model else load_activity_model()
        image = tf.keras.utils.load_img(args.image_path, target_size=IMAGE_SIZE, color_mode="rgb")
        image_array = tf.keras.utils.img_to_array(image)
        label, confidence, _ = predict_activity(model, np.expand_dims(image_array, axis=0))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Prediction error: could not read image or model: {exc}\n")

    print(f"Predicted Activity: {label.upper()}")
    print(f"Confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
