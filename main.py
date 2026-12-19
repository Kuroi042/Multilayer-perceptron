
def main():
    print("=== Multilayer Perceptron ===")
    print("1. Train model")
    print("2. Predict using saved model")

    choice = input("Choose an option: ")

    if choice == "1":
        from train import main as train_model
        train_model()

    elif choice == "2":
        from predict import main as predict_model
        predict_model()

    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()