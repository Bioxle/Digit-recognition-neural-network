import numpy as np


def flatten(images):
    return images.reshape(images.shape[0], -1).T


def normalize(images):
    return images.astype(np.float32) / 255.0



def one_hot(labels, num_classes=10):
    return np.eye(num_classes, dtype=np.float32)[labels].T
