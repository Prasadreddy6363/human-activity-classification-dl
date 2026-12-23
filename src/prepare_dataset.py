"""Dataset validation and reproducible train/validation loading."""

import random
from pathlib import Path
from typing import Tuple

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
CLASS_NAMES = ("Standing", "Walking")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.2
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def count_class_images(dataset_dir: Path = DATASET_DIR) -> dict[str, int]:
    """Validate required class folders and return their supported image counts."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_dir}\n"
            "Create dataset/Standing/ and dataset/Walking/, then add real images "
            "to each folder."
        )

    counts = {}
    for class_name in CLASS_NAMES:
        class_dir = dataset_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Required class folder is missing: {class_dir}\n"
                f"Create dataset/{class_name}/ and add real {class_name.lower()} "
                "images. Do not use generated or placeholder images for training."
            )

        counts[class_name] = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if counts[class_name] == 0:
            raise ValueError(
                f"No supported images found in {class_dir}.\n"
                f"Add JPG, JPEG, PNG, BMP, or GIF images to dataset/{class_name}/ "
                "before training."
            )

    return counts


def load_datasets(
    dataset_dir: Path = DATASET_DIR,
    batch_size: int = BATCH_SIZE,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, dict[str, int]]:
    """Load a deterministic, stratified file-level train/validation split."""
    counts = count_class_images(dataset_dir)
    train_paths = []
    train_labels = []
    validation_paths = []
    validation_labels = []
    rng = random.Random(SEED)

    for label, class_name in enumerate(CLASS_NAMES):
        class_paths = sorted(
            path
            for path in (dataset_dir / class_name).rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(class_paths) < 2:
            raise ValueError(
                f"At least two images are required in {dataset_dir / class_name} "
                "to create a stratified training/validation split."
            )

        rng.shuffle(class_paths)
        validation_count = min(
            max(int(len(class_paths) * VALIDATION_SPLIT), 1), len(class_paths) - 1
        )
        validation_paths.extend(class_paths[:validation_count])
        validation_labels.extend([label] * validation_count)
        train_paths.extend(class_paths[validation_count:])
        train_labels.extend([label] * (len(class_paths) - validation_count))

    def make_dataset(
        paths: list[Path], labels: list[int], shuffle: bool
    ) -> tf.data.Dataset:
        dataset = tf.data.Dataset.from_tensor_slices(
            ([str(path) for path in paths], labels)
        )
        if shuffle:
            dataset = dataset.shuffle(
                len(paths), seed=SEED, reshuffle_each_iteration=True
            )

        def load_image(
            path: tf.Tensor, label: tf.Tensor
        ) -> tuple[tf.Tensor, tf.Tensor]:
            image = tf.io.decode_image(
                tf.io.read_file(path), channels=3, expand_animations=False
            )
            image.set_shape((None, None, 3))
            image = tf.image.resize(image, IMAGE_SIZE)
            return image, tf.expand_dims(tf.cast(label, tf.float32), axis=-1)

        return (
            dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

    train_ds = make_dataset(train_paths, train_labels, shuffle=True)
    validation_ds = make_dataset(validation_paths, validation_labels, shuffle=False)

    return train_ds, validation_ds, counts


def main() -> None:
    """Validate dataset folders and show image counts and split settings."""
    try:
        counts = count_class_images()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Dataset error: {exc}") from exc

    print("Dataset image counts:")
    for class_name in CLASS_NAMES:
        print(f"  {class_name}: {counts[class_name]}")
    print(
        f"Validated {sum(counts.values())} images. "
        f"Using an {1 - VALIDATION_SPLIT:.0%}/{VALIDATION_SPLIT:.0%} "
        "training/validation split with seed "
        f"{SEED}."
    )
    print("Run `python src/train.py` to load the datasets and train the model.")


if __name__ == "__main__":
    main()
