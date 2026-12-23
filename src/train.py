"""Train, optionally fine-tune, and save the activity classifier."""

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from model import MODEL_PATH, build_model, compile_model
from prepare_dataset import CLASS_NAMES, PROJECT_ROOT, SEED, load_datasets


OUTPUT_DIR = PROJECT_ROOT / "outputs"
MAX_EPOCHS = 15


def _callbacks(checkpoint_path: Path) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.2,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def _combine_history(histories: Iterable[tf.keras.callbacks.History]) -> dict:
    combined = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    for history in histories:
        for key in combined:
            combined[key].extend(history.history.get(key, []))
    return combined


def _save_training_graphs(history: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["accuracy"]) + 1)

    for metric, title, filename, ylabel in (
        ("accuracy", "Training and Validation Accuracy", "accuracy_graph.png", "Accuracy"),
        ("loss", "Training and Validation Loss", "loss_graph.png", "Loss"),
    ):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history[metric], label="Training")
        plt.plot(epochs, history[f"val_{metric}"], label="Validation")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=150)
        plt.close()


def train(epochs: int = MAX_EPOCHS, fine_tune: bool = False, fine_tune_epochs: int = 5) -> None:
    tf.keras.utils.set_random_seed(SEED)
    train_ds, validation_ds, counts = load_datasets()
    print("Class order:", list(CLASS_NAMES))
    print("Image counts:")
    for class_name, count in counts.items():
        print(f"  {class_name}: {count}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = build_model()
    compile_model(model)
    model.summary()

    history_parts = []
    first_stage = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=epochs,
        callbacks=_callbacks(MODEL_PATH),
    )
    history_parts.append(first_stage)
    model = tf.keras.models.load_model(MODEL_PATH)
    baseline_loss, baseline_accuracy = model.evaluate(validation_ds, verbose=0)

    if fine_tune and baseline_accuracy >= 0.5:
        print(
            "Fine-tuning the last MobileNetV2 layers because validation "
            f"accuracy is {baseline_accuracy:.2%}."
        )
        base_model = next(
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model)
            and layer.name.lower().startswith("mobilenetv2")
        )
        base_model.trainable = True
        fine_tune_from = max(0, len(base_model.layers) - 30)
        for layer in base_model.layers[:fine_tune_from]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        compile_model(model, learning_rate=1e-5)
        fine_history = model.fit(
            train_ds,
            validation_data=validation_ds,
            epochs=fine_tune_epochs,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=2,
                    restore_best_weights=True,
                    verbose=1,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.2,
                    patience=1,
                    min_lr=1e-7,
                    verbose=1,
                ),
            ],
        )
        history_parts.append(fine_history)
        fine_loss, _ = model.evaluate(validation_ds, verbose=0)
        if fine_loss < baseline_loss:
            model.save(MODEL_PATH)
            print("Fine-tuned model improved validation loss and was saved.")
        else:
            model = tf.keras.models.load_model(MODEL_PATH)
            print("Fine-tuning did not improve validation loss; keeping the best model.")
    elif fine_tune:
        print(
            "Skipping fine-tuning because validation accuracy is below 50%; "
            "review the dataset and baseline results first."
        )

    final_loss, final_accuracy = model.evaluate(validation_ds, verbose=0)
    final_train_loss, final_train_accuracy = model.evaluate(train_ds, verbose=0)
    _save_training_graphs(_combine_history(history_parts))

    print(f"Best model saved to: {MODEL_PATH}")
    print(f"Final training accuracy: {final_train_accuracy:.2%}")
    print(f"Final validation accuracy: {final_accuracy:.2%}")
    print(f"Final training loss: {final_train_loss:.4f}")
    print(f"Final validation loss: {final_loss:.4f}")
    print(f"Training graphs saved to: {OUTPUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs", type=int, default=MAX_EPOCHS, help="Maximum initial training epochs."
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Optionally fine-tune the last MobileNetV2 layers after baseline training.",
    )
    parser.add_argument(
        "--fine-tune-epochs", type=int, default=5, help="Maximum fine-tuning epochs."
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.fine_tune_epochs < 1:
        parser.error("Epoch counts must be positive integers.")

    try:
        train(args.epochs, args.fine_tune, args.fine_tune_epochs)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Dataset/training error: {exc}\n")


if __name__ == "__main__":
    main()
