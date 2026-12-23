import numpy as np


def initialize_layer(n_in, n_out, rng, activation="relu"):
    if activation == "relu":
        W = rng.standard_normal((n_out, n_in)) * np.sqrt(2. / n_in)
    elif activation == "softmax":
        W = rng.standard_normal((n_out, n_in)) * np.sqrt(1. / n_in)

    b = np.zeros((n_out, 1))

    return W, b


def initialize_parameters(n_input, n_hidden1, n_hidden2,
                          n_output, seed=42):

    rng = np.random.default_rng(seed)

    W1,b1 = initialize_layer(n_input, n_hidden1, rng)
    W2,b2 = initialize_layer(n_hidden1, n_hidden2, rng)
    W3,b3 = initialize_layer(n_hidden2, n_output, rng, activation="softmax")

    return W1, b1, W2, b2, W3, b3