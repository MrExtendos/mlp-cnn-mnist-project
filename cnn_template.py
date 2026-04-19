import numpy as np
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ===================== Utility Functions ===================== #

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    x_shifted = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


# ===================== Data Loading ===================== #
def dataloader(train_dataset, test_dataset, batch_size=64):
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def load_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = torchvision.datasets.MNIST(
        root="./data/mnist", train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root="./data/mnist", train=False, download=True, transform=transform
    )
    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))
    return dataloader(train_dataset, test_dataset)


# ===================== CNN Structure ===================== #
class CNN:
    def __init__(self, input_size, num_filters, kernel_size, fc_output_size, lr):
        self.input_size = input_size
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.fc_output_size = fc_output_size
        self.lr = lr

        self.conv_output_size = input_size - kernel_size + 1
        self.flatten_size = num_filters * self.conv_output_size * self.conv_output_size

        self.kernels = np.random.randn(num_filters, kernel_size, kernel_size) * 0.01
        self.fc_w = np.random.randn(self.flatten_size, fc_output_size) * 0.01
        self.fc_b = np.zeros((1, fc_output_size))

    def im2col(self, x):
        batch_size, h, w = x.shape
        out_h = h - self.kernel_size + 1
        out_w = w - self.kernel_size + 1

        patches = []
        for i in range(out_h):
            for j in range(out_w):
                patch = x[:, i:i+self.kernel_size, j:j+self.kernel_size]
                patches.append(patch.reshape(batch_size, -1))

        # shape: [batch_size, out_h*out_w, kernel_size*kernel_size]
        return np.stack(patches, axis=1)

    def forward(self, x):
        self.x = x
        self.cols = self.im2col(x)  # [B, positions, K*K]

        kernel_matrix = self.kernels.reshape(self.num_filters, -1)  # [F, K*K]

        # [B, positions, F]
        conv = np.tensordot(self.cols, kernel_matrix, axes=([2], [1]))
        conv = np.transpose(conv, (0, 2, 1))

        self.conv_out = conv.reshape(
            x.shape[0],
            self.num_filters,
            self.conv_output_size,
            self.conv_output_size
        )

        self.relu_out = relu(self.conv_out)
        self.flat = self.relu_out.reshape(x.shape[0], -1)
        self.logits = np.dot(self.flat, self.fc_w) + self.fc_b
        outputs = softmax(self.logits)
        return outputs

    def backward(self, x, y, pred):
        batch_size = x.shape[0]

        # one-hot encode labels
        y_one_hot = np.zeros((batch_size, self.fc_output_size))
        y_one_hot[np.arange(batch_size), y] = 1

        # softmax + cross-entropy gradient
        dlogits = (pred - y_one_hot) / batch_size

        # fully connected gradients
        dfc_w = np.dot(self.flat.T, dlogits)
        dfc_b = np.sum(dlogits, axis=0, keepdims=True)
        dflat = np.dot(dlogits, self.fc_w.T)

        # reshape to conv output shape
        drelu = dflat.reshape(self.relu_out.shape)

        # ReLU backward
        dconv = drelu * (self.conv_out > 0)

        # reshape to [B, F, positions]
        dconv_reshaped = dconv.reshape(batch_size, self.num_filters, -1)

        # kernel gradients
        dkernels = np.zeros((self.num_filters, self.kernel_size * self.kernel_size))

        for f in range(self.num_filters):
            grad_f = np.sum(
                self.cols * dconv_reshaped[:, f, :][:, :, None],
                axis=(0, 1)
            )
            dkernels[f] = grad_f / batch_size

        dkernels = dkernels.reshape(self.num_filters, self.kernel_size, self.kernel_size)

        # update
        self.fc_w -= self.lr * dfc_w
        self.fc_b -= self.lr * dfc_b
        self.kernels -= self.lr * dkernels

    def train(self, x, y):
        pred = self.forward(x)
        eps = 1e-12
        loss = -np.mean(np.log(pred[np.arange(len(y)), y] + eps))
        self.backward(x, y, pred)
        return loss


# ===================== Training Process ===================== #
def main():
    # NOTE:
    # The CNN logic below was updated to use vectorized convolution math
    # instead of deeply nested per-pixel loops, so it keeps the same overall
    # training behavior but runs much faster for coursework testing.

    train_loader, test_loader = load_data()

    input_size = 28
    num_filters = 1
    kernel_size = 3
    fc_output_size = 10
    lr = 0.01
    num_epochs = 5

    model = CNN(input_size, num_filters, kernel_size, fc_output_size, lr)

    for epoch in range(num_epochs):
        total_loss = 0.0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            x = inputs.squeeze(1).numpy()
            y = labels.numpy()

            loss = model.train(x, y)
            total_loss += loss

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss:.4f}")

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss / len(train_loader):.4f}")

    correct_pred = 0
    total_pred = 0

    for inputs, labels in test_loader:
        x = inputs.squeeze(1).numpy()
        y = labels.numpy()

        pred = model.forward(x)
        predicted_labels = np.argmax(pred, axis=1)
        correct_pred += np.sum(predicted_labels == y)
        total_pred += len(labels)

    print(f"Test Accuracy: {correct_pred / total_pred:.4f}")


if __name__ == "__main__":
    main()