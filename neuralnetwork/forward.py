from .activations import relu, softmax
from .layers import dense


def forward(x, W1, b1, W2, b2, W3, b3):
    z1 = dense(x, W1, b1)
    a1 = relu(z1)

    z2 = dense(a1, W2, b2)
    a2 = relu(z2)

    z3 = dense(a2, W3, b3)
    a3 = softmax(z3)

    return a1, a2, a3, z1, z2