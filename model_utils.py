import numpy as np


class MLPInference:
    def __init__(self, weights_path: str):
        data = np.load(weights_path)
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, X):
        z1 = X @ self.w1 + self.b1
        a1 = self.sigmoid(z1)
        z2 = a1 @ self.w2 + self.b2
        return self.softmax(z2)

    def predict(self, X):
        probs = self.forward(X)
        preds = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        return preds, confidences, probs