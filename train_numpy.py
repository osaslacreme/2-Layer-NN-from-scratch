import argparse
import numpy as np

from mnist_idx import load_mnist_idx
from nn_numpy import TwoLayerNet, cross_entropy_loss, accuracy


def iterate_minibatches(X, y, batch_size, rng):
    n = X.shape[0]
    idx = np.arange(n)
    rng.shuffle(idx)
    for i in range(0, n, batch_size):
        batch_idx = idx[i : i + batch_size]
        yield X[batch_idx], y[batch_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mnist_dir",
        type=str,
        default=r"C:\Users\hp\OneDrive\Desktop\MNIST Neural Networks\data",
    )
    parser.add_argument("--subset", type=int, default=1000)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "sigmoid"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist_idx(args.mnist_dir, subset=args.subset)

    net = TwoLayerNet(
        input_dim=X_train.shape[1],
        hidden_dim=args.hidden_dim,
        num_classes=10,
        seed=args.seed,
    )

    rng = np.random.default_rng(args.seed)

    for epoch in range(1, args.epochs + 1):
        for Xb, yb in iterate_minibatches(X_train, y_train, args.batch_size, rng):
            probs = net.forward(Xb, activation=args.activation)
            grads = net.backward(yb)
            net.step(grads, lr=args.lr)

        train_probs = net.forward(X_train, activation=args.activation)
        train_loss = cross_entropy_loss(train_probs, y_train)
        train_acc = accuracy(train_probs, y_train)

        test_probs = net.forward(X_test[:1000], activation=args.activation)
        test_loss = cross_entropy_loss(test_probs, y_test[:1000])
        test_acc = accuracy(test_probs, y_test[:1000])

        print(
            f"epoch={epoch:02d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
        )


if __name__ == "__main__":
    main()
