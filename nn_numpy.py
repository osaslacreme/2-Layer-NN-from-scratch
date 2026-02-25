import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_backward(dout, out):
    return dout * out * (1.0 - out)


def relu(x):
    return np.maximum(0.0, x)


def relu_backward(dout, x):
    dx = dout.copy()
    dx[x <= 0.0] = 0.0
    return dx


def softmax(logits):
    z = logits - np.max(logits, axis=1, keepdims=True)
    expz = np.exp(z)
    return expz / np.sum(expz, axis=1, keepdims=True)


def cross_entropy_loss(probs, y):
    n = probs.shape[0]
    p = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
    return -np.mean(np.log(p))


def accuracy(probs, y):
    pred = np.argmax(probs, axis=1)
    return float(np.mean(pred == y))


class TwoLayerNet:
    def __init__(self, input_dim, hidden_dim, num_classes, seed=42, weight_scale=0.01):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((input_dim, hidden_dim)).astype(np.float32) * weight_scale)
        self.b1 = np.zeros((hidden_dim,), dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden_dim, num_classes)).astype(np.float32) * weight_scale)
        self.b2 = np.zeros((num_classes,), dtype=np.float32)
        self.cache = {}

    def forward(self, X, activation="relu"):
        z1 = X @ self.W1 + self.b1
        if activation == "relu":
            a1 = relu(z1)
        elif activation == "sigmoid":
            a1 = sigmoid(z1)
        else:
            raise ValueError("activation must be 'relu' or 'sigmoid'")

        logits = a1 @ self.W2 + self.b2
        probs = softmax(logits)

        self.cache = {
            "X": X,
            "z1": z1,
            "a1": a1,
            "logits": logits,
            "probs": probs,
            "activation": activation,
        }
        return probs

    def backward(self, y):
        X = self.cache["X"]
        z1 = self.cache["z1"]
        a1 = self.cache["a1"]
        probs = self.cache["probs"]
        activation = self.cache["activation"]

        n = X.shape[0]
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n

        dW2 = a1.T @ dlogits
        db2 = np.sum(dlogits, axis=0)

        da1 = dlogits @ self.W2.T
        if activation == "relu":
            dz1 = relu_backward(da1, z1)
        elif activation == "sigmoid":
            dz1 = sigmoid_backward(da1, sigmoid(z1))
        else:
            raise ValueError("activation must be 'relu' or 'sigmoid'")

        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def step(self, grads, lr):
        self.W1 -= lr * grads["W1"].astype(self.W1.dtype)
        self.b1 -= lr * grads["b1"].astype(self.b1.dtype)
        self.W2 -= lr * grads["W2"].astype(self.W2.dtype)
        self.b2 -= lr * grads["b2"].astype(self.b2.dtype)
