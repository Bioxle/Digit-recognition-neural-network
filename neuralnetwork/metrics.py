import numpy as np


def confusion_matrix(actual, predicted, num_classes=10):
    matrix = np.zeros((num_classes, num_classes), dtype=int)

    for a, p in zip(actual, predicted):
        matrix[a, p] += 1

    return matrix


def accuracy(matrix):
    return np.trace(matrix) / np.sum(matrix) * 100


def recall(matrix):
    diagonal = np.diag(matrix)
    totals = np.sum(matrix, axis=1)

    return np.divide(
        diagonal,
        totals,
        out=np.zeros_like(diagonal, dtype=float),
        where=totals != 0
    ) * 100