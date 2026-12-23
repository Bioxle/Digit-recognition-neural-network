import numpy as np
from pathlib import Path

from data.loader import load_preprocessed_mnist
from neuralnetwork.forward import forward


model_path = Path(__file__).parent / "model.npz"

with np.load(model_path) as model:
    parameters = (
        model["W1"], model["b1"],
        model["W2"], model["b2"],
        model["W3"], model["b3"]
    )

_, _, X_test, Y_test = load_preprocessed_mnist()

_, _, A3, _, _ = forward(X_test, *parameters)

predictions = np.argmax(A3, axis=0)
actual = np.argmax(Y_test, axis=0)

accuracy = np.mean(predictions == actual) * 100

print(f"Test accuracy: {accuracy:.2f}%")

from neuralnetwork.metrics import confusion_matrix, accuracy, recall

predicted = np.argmax(A3, axis=0)
actual = np.argmax(Y_test, axis=0)

matrix = confusion_matrix(actual, predicted)

print("Confusion matrix:")
print(matrix)

print(f"\nAccuracy: {accuracy(matrix):.2f}%")

print("\nRecall per digit:")
for digit, score in enumerate(recall(matrix)):
    print(f"Digit {digit}: {score:.2f}%")