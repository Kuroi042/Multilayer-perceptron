# from ..main import x_train, x_valid, y_train, y_valid
from fn_split import get_data
import numpy as np
rng = np.random.default_rng(seed=42)
from layers import Model , Layer

def main():
    sequentias = [
        Layer(23, 50),
        Layer(50, 30),
        Layer(30, 21),
        Layer(21, 15),
        Layer(15, 15),
        Layer(15, 15),
        Layer(15, 15),
        Layer(15, 15),
        Layer(15, 2, activation="softmax")
    ]
    x_train, x_valid, y_train, y_valid = get_data()
    model = Model()
    model.createNetwork(sequentias)

    history, val_history, train_acc, val_acc = model.fit(
        0.001, x_train, y_train, 1000, x_valid, y_valid,
        optimizer="rmsprop", patience=30, batch_size=30
    )

    model.Fullplot(history, val_history, train_acc, val_acc)
    model.save_model("./model/saved_model.npy", history, train_acc)

if __name__ == "__main__":
    main()
