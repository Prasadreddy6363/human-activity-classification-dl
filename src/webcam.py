"""Run smoothed, frame-based activity classification on a webcam feed."""

import argparse
from collections import deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from model import IMAGE_SIZE, load_activity_model, predict_activity


WINDOW_TITLE = "Human Activity Recognition - Live Detection"
SMOOTHING_WINDOW = 10


def run_webcam(model_path: Path, camera_index: int) -> None:
    model = load_activity_model(model_path)
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam index {camera_index}. Check camera permissions, "
            "connection, and whether another application is using it."
        )

    walking_scores = deque(maxlen=SMOOTHING_WINDOW)
    fps = 0.0
    previous_time = perf_counter()
    try:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                print("Webcam frame could not be read; stopping detection.")
                break

            resized = cv2.resize(frame, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            _, _, walking_probability = predict_activity(
                model, np.expand_dims(rgb_frame.astype(np.float32), axis=0)
            )
            walking_scores.append(walking_probability)
            smoothed_probability = float(np.mean(walking_scores))
            is_walking = smoothed_probability >= 0.5
            label = "Walking" if is_walking else "Standing"
            confidence = (
                smoothed_probability if is_walking else 1.0 - smoothed_probability
            )

            current_time = perf_counter()
            elapsed = current_time - previous_time
            previous_time = current_time
            if elapsed > 0:
                instantaneous_fps = 1.0 / elapsed
                fps = instantaneous_fps if fps == 0 else 0.9 * fps + 0.1 * instantaneous_fps

            color = (0, 255, 0) if label == "Standing" else (0, 0, 255)
            cv2.putText(
                frame,
                "Human Activity Recognition",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Activity: {label.upper()}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Confidence: {confidence:.2%}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_TITLE, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV webcam index.")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to a saved .keras model.",
    )
    args = parser.parse_args()
    try:
        run_webcam(args.model, args.camera) if args.model else run_webcam(
            Path(__file__).resolve().parents[1] / "models" / "activity_model.keras",
            args.camera,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"Webcam error: {exc}\n")


if __name__ == "__main__":
    main()
