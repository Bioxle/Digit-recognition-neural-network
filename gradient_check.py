import numpy as np
from neuralnetwork.forward import forward
from neuralnetwork.backward import backward
from neuralnetwork.losses import cross_entropy

rng = np.random.default_rng(42)

X = rng.random((4, 3))

Y = np.array([
    [1, 0, 1],
    [0, 1, 0]
])

W1 = rng.standard_normal((5, 4))
b1 = rng.standard_normal((5, 1))

W2 = rng.standard_normal((3, 5))
b2 = rng.standard_normal((3, 1))

W3 = rng.standard_normal((2, 3))
b3 = rng.standard_normal((2, 1))

A1, A2, A3, Z1, Z2 = forward(
    X, W1, b1, W2, b2, W3, b3
)

dW1, db1, dW2, db2, dW3, db3 = backward(
    X, Y, A1, A2, A3, Z1, Z2, W2, W3
)

def loss_function():
    _, _, A3, _, _ = forward(
        X, W1, b1, W2, b2, W3, b3
    )
    return cross_entropy(Y, A3)


def gradient_check(parameter, gradient, loss_function, h=1e-5):

    numerical_gradient = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):

        original = parameter[index]

        parameter[index] = original + h
        loss_plus = loss_function()

        parameter[index] = original - h
        loss_minus = loss_function()

        parameter[index] = original

        numerical_gradient[index] = (loss_plus - loss_minus) / (2*h)

    error = np.linalg.norm(gradient - numerical_gradient) / (
        np.linalg.norm(gradient)
        + np.linalg.norm(numerical_gradient)
        + 1e-12
    )

    return error



print("W1:", gradient_check(W1, dW1, loss_function))
print("b1:", gradient_check(b1, db1, loss_function))
print("W2:", gradient_check(W2, dW2, loss_function))
print("b2:", gradient_check(b2, db2, loss_function))
print("W3:", gradient_check(W3, dW3, loss_function))
print("b3:", gradient_check(b3, db3, loss_function))