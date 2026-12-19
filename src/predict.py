from fn_split import x_train, x_valid, y_train, y_valid ,plot_predictions
import numpy as np
rng = np.random.default_rng(seed=42)
from layers import Model
def main():
    model = Model()

    model.load_model("./model/saved_model.npy")
    pred = model.predict(x_valid)
    y_true = y_valid.to_numpy()
    loss  = model.evaluate(x_valid, y_valid)
    print(f"Validation Loss: {loss:.4f}")
    cm = plot_predictions( y_true,pred)
    print(cm)
if __name__ == main:
    main()
