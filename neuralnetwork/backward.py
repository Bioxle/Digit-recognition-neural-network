import numpy as np


def backward(X, Y, A1, A2, A3, Z1, Z2, W2, W3):

    # Output layer
    dZ3 = A3 - Y
    dW3 = dZ3 @ A2.T
    db3 = dZ3
    dA2 = W3.T @ dZ3

    # Second hidden layer
    jacobian2 = np.zeros((len(Z2), len(Z2)))

    for i in range(len(Z2)):
        if Z2[i, 0] > 0:
            jacobian2[i, i] = 1

    dZ2 = jacobian2.T @ dA2
    dW2 = dZ2 @ A1.T
    db2 = dZ2
    dA1 = W2.T @ dZ2

    # First hidden layer
    jacobian1 = np.zeros((len(Z1), len(Z1)))

    for i in range(len(Z1)):
        if Z1[i, 0] > 0:
            jacobian1[i, i] = 1

    dZ1 = jacobian1.T @ dA1
    dW1 = dZ1 @ X.T
    db1 = dZ1

    return dW1, db1, dW2, db2, dW3, db3


