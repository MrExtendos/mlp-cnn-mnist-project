import numpy as np
import struct
import gzip
from urllib.request import urlretrieve
from pathlib import Path
from mlp_template import MLP
from cnn_template import CNN
import os


class MNISTDataLoader:
    def __init__(self, batch_size=128, train=True):
        self.batch_size = batch_size
        self.train = train
        self.images, self.labels = self._load_data()
        self.num_samples = self.images.shape[0]
        self.indices = np.arange(self.num_samples)
        self.current_idx = 0

    def _download_and_load(self):
        data_dir = Path("./mnist_data")
        data_dir.mkdir(exist_ok=True)

        files = {
            "train_images": "train-images-idx3-ubyte.gz",
            "train_labels": "train-labels-idx1-ubyte.gz",
            "test_images": "t10k-images-idx3-ubyte.gz",
            "test_labels": "t10k-labels-idx1-ubyte.gz",
        }
        base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"

        for fname in files.values():
            path = data_dir / fname
            if not path.exists():
                print(f"Downloading {fname}...")
                urlretrieve(base_url + fname, path)

        if self.train:
            img_path = data_dir / files["train_images"]
            lbl_path = data_dir / files["train_labels"]
        else:
            img_path = data_dir / files["test_images"]
            lbl_path = data_dir / files["test_labels"]

        with gzip.open(img_path, "rb") as f:
            _, num, rows, cols = struct.unpack(">IIII", f.read(16))
            images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)

        with gzip.open(lbl_path, "rb") as f:
            _, num = struct.unpack(">II", f.read(8))
            labels = np.frombuffer(f.read(), dtype=np.uint8)

        return images, labels

    def _load_data(self):
        return self._download_and_load()

    def __iter__(self):
        np.random.shuffle(self.indices)
        self.current_idx = 0
        return self

    def __next__(self):
        if self.current_idx >= self.num_samples:
            raise StopIteration

        start = self.current_idx
        end = min(start + self.batch_size, self.num_samples)
        batch_indices = self.indices[start:end]
        self.current_idx = end

        batch_images = self.images[batch_indices].astype(np.float32) / 255.0
        batch_labels = self.labels[batch_indices]
        return batch_images, batch_labels

    def __len__(self):
        return (self.num_samples + self.batch_size - 1) // self.batch_size


def load_data():
    train_loader = MNISTDataLoader(batch_size=128, train=True)
    test_loader = MNISTDataLoader(batch_size=128, train=False)
    print("The number of training data:", train_loader.num_samples)
    print("The number of testing data:", test_loader.num_samples)
    return train_loader, test_loader


def save_mlp_model(model, path="../../backend/saved_models/mnist_mlp.npz"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        w1=model.w1,
        b1=model.b1,
        w2=model.w2,
        b2=model.b2
    )


def run_mlp():
    print("\n" + "=" * 50)
    print("Running MLP")
    print("=" * 50)

    train_loader, test_loader = load_data()

    input_size = 28 * 28
    hidden_size = 128
    output_size = 10
    lr = 0.1
    num_epochs = 30

    model = MLP(input_size, hidden_size, output_size, lr)

    for epoch in range(num_epochs):
        total_loss = 0.0

        for inputs, labels in train_loader:
            x = inputs.reshape(-1, input_size)
            y = labels

            loss = model.train(x, y)
            total_loss += loss

        print(f"MLP Epoch {epoch+1}/{num_epochs}, Loss: {total_loss / len(train_loader):.6f}")

    correct_pred = 0
    total_pred = 0

    for inputs, labels in test_loader:
        x = inputs.reshape(-1, input_size)
        y = labels

        pred = model.forward(x)
        predicted_labels = np.argmax(pred, axis=1)

        correct_pred += np.sum(predicted_labels == y)
        total_pred += len(labels)

    accuracy = correct_pred / total_pred
    print(f"MLP Test Accuracy: {accuracy:.4f}")

    save_mlp_model(model)
    print("Saved MLP model to ../../backend/saved_models/mnist_mlp.npz")


def run_cnn():
    print("\n" + "=" * 50)
    print("Running CNN")
    print("=" * 50)

    train_loader = MNISTDataLoader(batch_size=64, train=True)
    test_loader = MNISTDataLoader(batch_size=64, train=False)

    input_size = 28
    num_filters = 8
    kernel_size = 3
    fc_output_size = 10
    lr = 0.01
    num_epochs = 5

    model = CNN(input_size, num_filters, kernel_size, fc_output_size, lr)

    for epoch in range(num_epochs):
        total_loss = 0.0

        for inputs, labels in train_loader:
            x = inputs
            y = labels

            loss = model.train(x, y)
            total_loss += loss

        print(f"CNN Epoch {epoch+1}/{num_epochs}, Loss: {total_loss / len(train_loader):.6f}")

    correct_pred = 0
    total_pred = 0

    for inputs, labels in test_loader:
        x = inputs
        y = labels

        pred = model.forward(x)
        predicted_labels = np.argmax(pred, axis=1)

        correct_pred += np.sum(predicted_labels == y)
        total_pred += len(labels)

    accuracy = correct_pred / total_pred
    print(f"CNN Test Accuracy: {accuracy:.4f}")


def main():
    run_mlp()
    run_cnn()


if __name__ == "__main__":
    main()