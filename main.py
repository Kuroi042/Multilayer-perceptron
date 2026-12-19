from fn_split import get_data

def main():
    print("=== Multilayer Perceptron ===")
    print("1. Load and prepare dataset")
    print("2. Train model")
    print("3. Predict using saved model")


    choice = input("Choose an option: ")

    if choice == "2":
        from train import main as train_model
        train_model()

    elif choice == "3":
        from predict import main as predict_model
        predict_model()
    elif choice == "1":
        from fn_split import get_data
        x_train, x_valid, y_train, y_valid = get_data()
        print("Dataset loaded successfully!")
        print("Training features:", x_train.shape)
        print("Validation features:", x_valid.shape)
        print("Training labels:", y_train.shape)
        print("Validation labels:", y_valid.shape)
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()