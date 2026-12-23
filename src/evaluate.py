"""Evaluate the saved model and write a confusion-matrix visualization."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from model import CLASS_NAMES, load_activity_model
from prepare_dataset import PROJECT_ROOT, load_datasets


def main() -> None:
    try:
        _, validation_ds, counts = load_datasets()
        model = load_activity_model()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Evaluation error: {exc}") from exc

    print("Dataset image counts:", counts)
    true_labels = np.concatenate(
        [labels.numpy().reshape(-1).astype(int) for _, labels in validation_ds]
    )
    probabilities = model.predict(validation_ds, verbose=0).reshape(-1)
    predicted_labels = (probabilities >= 0.5).astype(int)

    print(f"Accuracy:  {accuracy_score(true_labels, predicted_labels):.4f}")
    print(f"Precision: {precision_score(true_labels, predicted_labels, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(true_labels, predicted_labels, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(true_labels, predicted_labels, zero_division=0):.4f}")
    print("\nClass-wise classification report:")
    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix",
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    matrix_path = output_dir / "confusion_matrix.png"
    figure.savefig(matrix_path, dpi=150)
    plt.close(figure)
    print(f"Confusion matrix saved to: {matrix_path}")


if __name__ == "__main__":
    main()
