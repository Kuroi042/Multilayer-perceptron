import numpy as np
import matplotlib.pyplot as plt

from src.layers import Model


def confusion_matrix(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    matrix = np.zeros((2, 2), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual, predicted] += 1
    return matrix


def plot_predictions(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    classes = ["Benign (B)", "Malignant (M)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted diagnosis")
    ax.set_ylabel("Actual diagnosis")
    ax.set_title("Confusion Matrix")
    threshold = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black",
                    fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.show()
    return cm


def main(data):
    _, x_valid, _, y_valid = data
    model = Model()
    model.load_model("./model/saved_model.npy")
    pred = model.predict(x_valid)
    y_true = y_valid.to_numpy()
    loss, accuracy, mse, rms = model.evaluate(x_valid, y_valid)
    print(
        f"Validation Loss: {loss:.4f}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"MSE: {mse:.4f}\n"
        f"RMS: {rms:.4f}"
    )
    print(plot_predictions(y_true, pred))


if __name__ == "__main__":
    from src.fn_split import get_data
    main(get_data("data.csv"))
