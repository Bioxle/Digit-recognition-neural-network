import numpy as np
from pathlib import Path
from urllib.request import urlretrieve
from .preprocessing import flatten, normalize, one_hot


URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

DATA_PATH = Path(__file__).parent / "mnist.npz"


def load_mnist():

    if not DATA_PATH.exists():
        print("Downloading MNIST...")
        urlretrieve(URL, DATA_PATH)
        print("Download completed.")

    with np.load(DATA_PATH) as dataset:
        X_train = dataset["x_train"]
        Y_train = dataset["y_train"]
        X_test = dataset["x_test"]
        Y_test = dataset["y_test"]

    return X_train, Y_train, X_test, Y_test


def load_preprocessed_mnist():
    X_train, Y_train, X_test, Y_test = load_mnist()
    X_train = normalize(flatten(X_train))
    X_test = normalize(flatten(X_test))
    Y_train = one_hot(Y_train)
    Y_test = one_hot(Y_test)

    return X_train, Y_train, X_test, Y_test