"""Training and validation curve plotting."""

from collections.abc import Sequence

import matplotlib.pyplot as plt


def plot_curves(
    history: Sequence[float],
    val_history: Sequence[float],
    train_acc: Sequence[float] | None = None,
    val_acc: Sequence[float] | None = None,
    *,
    show: bool = True,
):
    """Plot loss and, when supplied, accuracy over training epochs.

    Returns the Matplotlib ``(figure, axes)`` pair so callers can save or
    further customize the plot.  ``show=False`` is useful in scripts and
    tests that want to save the figure without opening a window.
    """
    if len(history) != len(val_history):
        raise ValueError("history and val_history must have the same length")
    if (train_acc is None) != (val_acc is None):
        raise ValueError("train_acc and val_acc must be provided together")
    if train_acc is not None and len(train_acc) != len(val_acc):
        raise ValueError("train_acc and val_acc must have the same length")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history) + 1)

    axes[0].plot(epochs, history, label="train")
    axes[0].plot(epochs, val_history, label="valid")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    if train_acc is not None:
        accuracy_epochs = range(1, len(train_acc) + 1)
        axes[1].plot(accuracy_epochs, train_acc, label="train")
        axes[1].plot(accuracy_epochs, val_acc, label="valid")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Accuracy")
        axes[1].legend()
    else:
        axes[1].set_visible(False)

    fig.tight_layout()
    if show:
        plt.show()
    return fig, axes
