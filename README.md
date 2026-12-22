# Building a Multilayer Perceptron from Scratch with NumPy

This project is a beginner-friendly introduction to neural networks. Instead of using TensorFlow or PyTorch, it implements a multilayer perceptron (MLP) with NumPy:

- forward propagation and activations
- cross-entropy loss
- backpropagation and RMSProp
- mini-batch training
- validation metrics and a confusion matrix

The model uses the Wisconsin Breast Cancer Diagnostic dataset to classify a tumor as **benign (B)** or **malignant (M)**.

## The idea behind the project

A neural network learns by making a prediction, measuring how wrong it is, and adjusting its weights. The process repeats until the predictions improve.

```text
23 features → hidden layers → 2 output neurons
                                  ├─ benign
                                  └─ malignant
```

The dataset contains measurements such as radius, texture, perimeter, area, and concavity. Each row becomes one training example, and each feature becomes an input to the first layer.

## What happens during training?

### 1. Split and standardize the data

The program reads `data.csv`, converts `B` to `0` and `M` to `1`, and separates the data into training and validation sets. Twenty percent is kept for validation. Feature values are standardized using the training-set mean and standard deviation so the inputs have a similar scale.

The project uses 23 selected features, so the first layer is `Layer(23, 50)`.

### 2. Shuffle and create mini-batches

An **epoch** means the model has trained on the complete training set once. At the beginning of every epoch, rows are shuffled so the model does not depend on their original order.

The training set is divided into mini-batches. With a batch size of 30, the model processes 30 rows at a time. For example, 455 training rows require about 16 mini-batches per epoch. The weights are updated after every mini-batch, not only after the complete epoch.

### 3. Forward propagation

For each layer, the model calculates a weighted sum:

```text
Z = X @ W + b
```

`Z` is the raw value. The activation function transforms it into `A`:

```text
A = sigmoid(Z)       # hidden layers
A = softmax(Z)       # final layer
```

The activation from one layer becomes the input to the next. Sigmoid introduces non-linearity in the hidden layers; without an activation function, stacked layers would still behave like one linear operation. Softmax turns the two output values into probabilities whose sum is 1, such as `[0.90, 0.10]`.

The model saves every activation because backpropagation needs those values later.

### 4. Calculate the loss

Target labels are converted to one-hot vectors:

```text
0 → [1, 0]  # benign
1 → [0, 1]  # malignant
```

The project uses categorical cross-entropy. It gives a small loss when the model assigns a high probability to the correct class and a large loss when it is confident but wrong.

### 5. Backpropagation and weight updates

Backpropagation sends the error from the output layer toward the first layer. It calculates how much each weight and bias contributed to the loss. These values are called gradients.

For the output layer:

```text
dZ = (prediction - target) / batch_size
```

For a layer, the weight gradient is calculated from the previous activation and the error:

```text
dW = previous_activation.T @ dZ
```

The weights are adjusted to reduce the next loss:

```text
new_weight = old_weight - learning_rate × gradient
```

This project uses RMSProp to scale updates using a moving average of recent gradient squares. It also uses early stopping: if validation loss stops improving for 30 epochs, training ends and the best weights are restored.

## Project structure

```text
.
├── data.csv                 # Breast cancer dataset
├── main.py                  # Interactive entry point
├── note.txt                 # Learning notes
├── model/saved_model.npy    # Saved weights and metadata
└── src/
    ├── activations.py       # Sigmoid, derivative, and softmax
    ├── fn_split.py          # Loading, encoding, splitting, standardizing
    ├── layers.py            # Layer, Model, training, evaluation
    ├── predict.py           # Metrics and confusion matrix
    ├── train.py             # Network architecture and settings
    └── test.py              # Exploratory notes and loss examples
```

## Run the project

### Requirements

- Python 3.13 or newer
- NumPy, pandas, scikit-learn, and matplotlib

The dependencies are listed in `pyproject.toml`. With `uv`, install them with:

```bash
uv sync
```

With regular Python, create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install numpy pandas scikit-learn matplotlib
```

Start the interactive program from the project root:

```bash
python main.py
```

When prompted, enter:

```text
data.csv
```

Then choose the menu options in this order:

1. **Split dataset**
2. **Train model**
3. **Predict using the trained model**

Training runs for up to 1,000 epochs, although early stopping can finish sooner. A training/validation graph appears after training. The weights are saved to `model/saved_model.npy`, and prediction prints validation loss, accuracy, MSE, RMS, and a confusion matrix.

## Example results

The training curves show the training and validation loss decreasing together, while accuracy reaches about 98% on the validation set:

![Training and validation loss and accuracy curves](curves.png)

The confusion matrix below compares the actual diagnosis with the model's prediction. It correctly classifies 72 benign and 40 malignant samples, with 2 malignant samples classified as benign:

![Confusion matrix for the validation set](cm.png)

## Run the main pieces separately

```bash
python src/train.py       # train with data.csv
python src/predict.py     # evaluate the saved model
```

## How to read the results

- **Loss**: how wrong the probability predictions are; lower is better.
- **Accuracy**: the fraction of correctly classified validation rows; higher is better.
- **MSE**: mean squared difference between predictions and one-hot targets; lower is better.
- **RMS**: the square root of MSE; lower is better.
- **Confusion matrix**: rows show actual classes and columns show predicted classes.

## Suggested learning path

If neural networks are new to you, read the code in this order:

1. `src/fn_split.py` to understand the data.
2. `src/activations.py` to understand sigmoid and softmax.
3. `Layer.forward()` in `src/layers.py` to see forward propagation.
4. `Model.fit()` to see epochs and mini-batches.
5. `Model.backward_propagation()` to see gradient updates.
6. `src/predict.py` to see evaluation.

The `note.txt` and `src/test.py` files contain additional explanations and examples for cross-entropy, array shapes, and backpropagation.
