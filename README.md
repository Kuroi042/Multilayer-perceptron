# Multilayer Perceptron from Scratch

A NumPy implementation of a multilayer perceptron for breast-cancer diagnosis using the Wisconsin Diagnostic Breast Cancer dataset. It includes preprocessing, forward and backward propagation, RMSProp, mini-batch training, early stopping, evaluation metrics, training curves, and a confusion matrix.

## Presentation

![Command-line presentation](src/multilayerperceptron/multilayer_perceptron_exe.gif)

## Setup and usage

Requires Python 3.13+.

```bash
uv sync
python main.py
```

When prompted:

1. Enter `data.csv`.
2. Choose `1` to split the dataset.
3. Choose `2` to train the model.
4. Choose `3` to evaluate predictions.
5. Choose `4` to exit.

Enter `q` at the dataset prompt to quit.

The trained model is saved to `model/saved_model.npy`.

## Further reading

For a beginner-friendly explanation of the project, read the [Medium guide](https://medium.com/@penpenpino/building-a-multilayer-perceptron-from-scratch-a-beginners-guide-42-multilayer-perceptron-project-63c3b3cef351).

## Project structure

```text
main.py                         Interactive entry point
data.csv                        Breast-cancer dataset
src/                            MLP implementation
src/multilayerperceptron/       Plotting helpers and result images
model/saved_model.npy           Saved model
```

## Results

![Training curves](src/multilayerperceptron/curves.png)

![Confusion matrix](src/multilayerperceptron/cm.png)
