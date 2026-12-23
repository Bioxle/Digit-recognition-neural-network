import numpy as np


def create_mini_batches(X, Y, batch_size, rng):
    m = X.shape[1]
    indices = rng.permutation(m)

    for start in range(0, m, batch_size):
        batch_indices = indices[start:start + batch_size]

        yield X[:, batch_indices], Y[:, batch_indices]