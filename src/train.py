from src.layers import Model, Layer


def main(data):
    x_train, x_valid, y_train, y_valid = data
    sequential_layers = [
        Layer(23, 50), Layer(50, 30), Layer(30, 21), Layer(21, 15),
        Layer(15, 15), Layer(15, 15), Layer(15, 15), Layer(15, 15),
        Layer(15, 2, activation="softmax"),
    ]

    model = Model()
    model.createNetwork(sequential_layers)
    history, val_history, train_acc, val_acc = model.fit(
        0.001, x_train, y_train, 1000, x_valid, y_valid,
        optimizer="rmsprop", patience=30, batch_size=30,
    )
    model.Fullplot(history, val_history, train_acc, val_acc)
    model.save_model("./model/saved_model.npy", history, train_acc)
    print("Model trained and saved successfully.")


if __name__ == "__main__":
    from src.fn_split import get_data
    main(get_data("data.csv"))
