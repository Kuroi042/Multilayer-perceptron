from fn_split import get_data , plot_predictions 
import numpy as np
rng = np.random.default_rng(seed=42)
from layers import Model
def main():
    model = Model()
    x_train, x_valid, y_train, y_valid = get_data()
    model.load_model("./model/saved_model.npy")
    pred = model.predict(x_valid)
    y_true = y_valid.to_numpy()
    loss , accuracy   = model.evaluate(x_valid, y_valid)
    print(f"Validation Loss: {loss:.4f} \nAccuracy: {accuracy}")
    cm = plot_predictions( y_true,pred)
    print(cm)
if __name__ == main:
    main()
