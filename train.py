import numpy as np

from pathlib import Path

from data.loader import load_preprocessed_mnist
from data.batches import create_mini_batches
from gradient_check import db3

from neuralnetwork.forward import forward
from neuralnetwork.backward import backward
from neuralnetwork.initialization import initialize_parameters
from neuralnetwork.optimizers import update_parameters
from neuralnetwork.losses import cross_entropy


LEARNING_RATE = 0.05
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42


def train(X, Y, epochs, batch_size, learning_rate, seed=42):

    rng = np.random.default_rng(seed)

    parameters = initialize_parameters(
        X.shape[0], 128, 64, Y.shape[0], seed
    )

    W1, b1, W2, b2, W3, b3 = parameters

    loss_history = []

    for epoch in range(epochs):

        epoch_loss = 0

        for X_batch, Y_batch in create_mini_batches(
                X, Y, batch_size, rng
        ):

            # Forward propagation
            a1, a2, a3, z1, z2 = forward(X_batch, *parameters)

            # Calculate loss
            loss = cross_entropy(Y_batch, a3)

            # Backpropagation
            gradients = backward(
                X_batch, Y_batch, a1, a2, a3, z1, z2, W2, W3
            )

            # Gradient descent
            update_parameters(parameters, gradients, learning_rate)

            # Accumulate weighted loss
            epoch_loss += X_batch.shape[1] * loss

        epoch_loss /= X.shape[1]
        loss_history.append(epoch_loss)

        print(f"Epoch {epoch + 1}/{epochs} | Loss: {epoch_loss:.6f}")

    return parameters, loss_history


if __name__ == "__main__":

    X_train, Y_train, X_test, Y_test = load_preprocessed_mnist()

    parameters, loss_history = train(
        X_train,
        Y_train,
        EPOCHS,
        BATCH_SIZE,
        LEARNING_RATE,
        SEED
    )

    model_path = Path(__file__).parent / "model.npz"

    np.savez(
        model_path,
        W1=parameters[0],
        b1=parameters[1],
        W2=parameters[2],
        b2=parameters[3],
        W3=parameters[4],
        b3=parameters[5],
        loss_history=loss_history
    )

    print(f"Model saved to {model_path}")
