from src.fn_split import get_data
from src.predict import main as predict_model
from src.train import main as train_model


def _print_startup_status():
    print(r"""
███╗   ███╗██╗   ██╗██╗  ████████╗██╗██╗      █████╗ ██╗   ██╗███████╗██████╗
████╗ ████║██║   ██║██║  ╚══██╔══╝██║██║     ██╔══██╗╚██╗ ██╔╝██╔════╝██╔══██╗
██╔████╔██║██║   ██║██║     ██║   ██║██║     ███████║ ╚████╔╝ █████╗  ██████╔╝
██║╚██╔╝██║██║   ██║██║     ██║   ██║██║     ██╔══██║  ╚██╔╝  ██╔══╝  ██╔══██╗
██║ ╚═╝ ██║╚██████╔╝███████╗ ██║   ██║███████╗██║  ██║   ██║   ███████╗██║  ██║
╚═╝     ╚═╝ ╚═════╝ ╚══════╝ ╚═╝   ╚═╝╚══════╝╚═╝  ╚═╝   ╚═╝   ╚══════╝╚═╝  ╚═╝
                           P E R C E P T R O N
""")
    print("Status: Multilayer perceptron is in good shape")
    print("Architecture: 23 input features | 9 layers | 2 output neurons")


def _print_menu():
    print("\n=== Multilayer Perceptron | Neurons at work ===")
    print("1. Split dataset")
    print("2. Train model")
    print("3. Predict using the trained model")
    print("4. Exit")


def main():
    _print_startup_status()

    while True:
        file_path = input("Enter dataset path (or 'q' to quit): ").strip()
        if file_path.lower() == "q":
            return

        data = None
        trained = False
        print(f"Loading dataset: {file_path}")

        while True:
            _print_menu()
            choice = input("Choose an option: ").strip()

            if choice == "1":
                try:
                    data = get_data(file_path)
                except (FileNotFoundError, ValueError, KeyError) as exc:
                    print(f"Could not load dataset: {exc}")
                    continue

                x_train, x_valid, y_train, y_valid = data
                trained = False
                print("Dataset split successfully!")
                print("Training features:", x_train.shape)
                print("Validation features:", x_valid.shape)
                print("Training labels:", y_train.shape)
                print("Validation labels:", y_valid.shape)

            elif choice == "2":
                if data is None:
                    print("Please split the dataset first (step 1).")
                    continue
                train_model(data)
                trained = True

            elif choice == "3":
                if data is None:
                    print("Please split the dataset first (step 1).")
                    continue
                if not trained:
                    print("Please train the model first (step 2).")
                    continue
                predict_model(data)
                print("Steps 1, 2, and 3 are complete. You can now choose a new dataset.")
                break

            elif choice == "4":
                return
            else:
                print("Invalid choice!")


if __name__ == "__main__":
    main()
