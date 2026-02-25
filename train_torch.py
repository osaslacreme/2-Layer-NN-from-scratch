import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from mnist_idx import load_mnist_idx


class TwoLayerTorch(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, activation="relu"):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        if activation == "relu":
            self.act = nn.ReLU()
        elif activation == "sigmoid":
            self.act = nn.Sigmoid()
        else:
            raise ValueError("activation must be 'relu' or 'sigmoid'")

    def forward(self, x):
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x


def accuracy_from_logits(logits, y):
    pred = torch.argmax(logits, dim=1)
    return (pred == y).float().mean().item()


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

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    X_train, y_train, X_test, y_test = load_mnist_idx(args.mnist_dir, subset=args.subset)

    X_train_t = torch.from_numpy(X_train).float()
    y_train_t = torch.from_numpy(y_train).long()
    X_test_t = torch.from_numpy(X_test[:1000]).float()
    y_test_t = torch.from_numpy(y_test[:1000]).long()

    model = TwoLayerTorch(X_train.shape[1], args.hidden_dim, 10, activation=args.activation)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

    n = X_train_t.shape[0]
    for epoch in range(1, args.epochs + 1):
        idx = torch.randperm(n)
        for i in range(0, n, args.batch_size):
            batch_idx = idx[i : i + args.batch_size]
            xb = X_train_t[batch_idx]
            yb = y_train_t[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            train_logits = model(X_train_t)
            train_loss = criterion(train_logits, y_train_t).item()
            train_acc = accuracy_from_logits(train_logits, y_train_t)

            test_logits = model(X_test_t)
            test_loss = criterion(test_logits, y_test_t).item()
            test_acc = accuracy_from_logits(test_logits, y_test_t)

        print(
            f"epoch={epoch:02d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
        )


if __name__ == "__main__":
    main()
