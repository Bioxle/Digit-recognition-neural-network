import numpy as np


def cross_entropy(y, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1.0)
    return -np.sum(y * np.log(y_pred)) / y.shape[1]