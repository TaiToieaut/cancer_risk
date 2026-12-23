"""Hồi quy logistic tự cài đặt bằng NumPy, huấn luyện bằng mini-batch gradient descent.

    p = σ(w·x + b),   σ(z) = 1 / (1 + e^-z)
    Loss (cross-entropy) = -mean[ y log p + (1-y) log(1-p) ] + (l2/2)·||w||²
    Gradient:  ∂L/∂w = Xᵀ(p - y)/n + l2·w ,   ∂L/∂b = mean(p - y)
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def bce(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class LogisticRegressionGD:
    def __init__(self, lr=0.5, epochs=40, batch_size=256, l2=1e-4, lr_decay=0.93, seed=0):
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.l2, self.lr_decay, self.seed = l2, lr_decay, seed

    def fit(self, X, y, X_val=None, y_val=None):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        X = X.astype(np.float64)
        self.w = np.zeros(d)
        self.b = float(np.log(y.mean() / (1 - y.mean())))      # khởi tạo bằng log-odds của tỉ lệ nền
        self.history = {"train_loss": [], "val_loss": []}
        lr = self.lr
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = order[s:s + self.batch_size]
                err = sigmoid(X[idx] @ self.w + self.b) - y[idx]
                self.w -= lr * (X[idx].T @ err / len(idx) + self.l2 * self.w)
                self.b -= lr * err.mean()
            lr *= self.lr_decay
            self.history["train_loss"].append(bce(y, self.predict_proba(X)))
            if X_val is not None:
                self.history["val_loss"].append(bce(y_val, self.predict_proba(X_val)))
        return self

    def predict_proba(self, X):
        return sigmoid(np.asarray(X, dtype=np.float64) @ self.w + self.b)
