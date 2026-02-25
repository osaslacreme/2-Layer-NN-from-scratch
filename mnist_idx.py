import os
import struct
import numpy as np


def _read_idx_header(f):
    magic = f.read(4)
    if len(magic) != 4:
        raise ValueError("Invalid IDX file: cannot read magic")
    _, data_type, num_dims = struct.unpack(">HBB", magic)
    dims = struct.unpack(">" + "I" * num_dims, f.read(4 * num_dims))
    return data_type, dims


def read_idx(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        data_type, dims = _read_idx_header(f)
        if data_type != 0x08:
            raise ValueError(f"Unsupported IDX data type: {data_type}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(dims)


def load_mnist_idx(mnist_dir: str, subset: int | None = None):
    train_images_path = os.path.join(mnist_dir, "train-images.idx3-ubyte")
    train_labels_path = os.path.join(mnist_dir, "train-labels.idx1-ubyte")
    test_images_path = os.path.join(mnist_dir, "t10k-images.idx3-ubyte")
    test_labels_path = os.path.join(mnist_dir, "t10k-labels.idx1-ubyte")

    x_train = read_idx(train_images_path).astype(np.float32)
    y_train = read_idx(train_labels_path).astype(np.int64)
    x_test = read_idx(test_images_path).astype(np.float32)
    y_test = read_idx(test_labels_path).astype(np.int64)

    if subset is not None:
        x_train = x_train[:subset]
        y_train = y_train[:subset]

    x_train = (x_train / 255.0).reshape(x_train.shape[0], -1)
    x_test = (x_test / 255.0).reshape(x_test.shape[0], -1)

    return x_train, y_train, x_test, y_test
