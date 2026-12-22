import numpy as np

from src.layers import Model
try:
    from multilayerperceptron.cm import confusion_matrix, plot_confusion_matrix
except ModuleNotFoundError:  # Direct execution from the repository root.
    from src.multilayerperceptron.cm import confusion_matrix, plot_confusion_matrix


def plot_predictions(y_true, y_pred):
    cm, _, _ = plot_confusion_matrix(y_true, y_pred)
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
