import numpy as np


def softmax(x):
    x = np.asarray(x)
    values = np.exp(x - np.max(x, axis=1, keepdims=True))
    return values / np.sum(values, axis=1, keepdims=True)


def cross_entropy(predicted, target):
    probabilities = np.clip(predicted, 0.0000001, 1)
    loss = target * np.log(probabilities)
    return float(-np.mean(np.sum(loss, axis=1)))


if __name__ == "__main__":
    predictions = np.array([[1.0, 0.0], [0.0, 1.0]])
    targets = np.array([[0, 1], [1, 0]])
    print(cross_entropy(predictions, targets))
