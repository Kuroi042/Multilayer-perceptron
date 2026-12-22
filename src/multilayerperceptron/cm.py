"""Confusion-matrix calculation and plotting."""

import numpy as np
import matplotlib.pyplot as plt


def confusion_matrix(y_true, y_pred, *, labels=(0, 1)):
    """Return a confusion matrix with rows as actual and columns as predicted."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if y_true.size != y_pred.size:
        raise ValueError("y_true and y_pred must have the same number of items")

    labels = np.asarray(labels)
    label_to_index = {label: index for index, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        try:
            matrix[label_to_index[actual], label_to_index[predicted]] += 1
        except KeyError as exc:
            raise ValueError(f"unknown class label: {exc.args[0]!r}") from exc
    return matrix


def plot_confusion_matrix(
    y_true,
    y_pred,
    *,
    class_names=("Benign (B)", "Malignant (M)"),
    show: bool = True,
):
    """Plot and return ``(matrix, figure, axes)`` for a set of predictions."""
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    positions = np.arange(len(class_names))
    ax.set_xticks(positions, labels=class_names)
    ax.set_yticks(positions, labels=class_names)
    ax.set_xlabel("Predicted diagnosis")
    ax.set_ylabel("Actual diagnosis")
    ax.set_title("Confusion Matrix")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=16,
                fontweight="bold",
            )
    fig.tight_layout()
    if show:
        plt.show()
    return matrix, fig, ax
