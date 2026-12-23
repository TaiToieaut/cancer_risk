"""Mạng nơ-ron nhiều lớp (MLP) tự xây bằng PyTorch, tự viết vòng lặp huấn luyện.

Kiến trúc:  d -> Linear(64) -> ReLU -> Dropout -> Linear(32) -> ReLU -> Dropout -> Linear(1) -> sigmoid
Loss: Binary Cross-Entropy.  Tối ưu: Adam + weight decay (L2).  Chống overfitting: Dropout + dừng sớm
(early stopping) theo loss trên tập validation.
"""
import copy

import numpy as np
import torch
import torch.nn as nn


def build_net(d_in, hidden=(64, 32), dropout=0.2):
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class MLPClassifier:
    def __init__(self, d_in, hidden=(64, 32), dropout=0.2, seed=0):
        torch.manual_seed(seed)
        self.d_in, self.hidden, self.dropout = d_in, tuple(hidden), dropout
        self.net = build_net(d_in, self.hidden, dropout)
        self.history = {"train_loss": [], "val_loss": []}

    def fit(self, X, y, X_val, y_val, epochs=100, lr=1e-3, weight_decay=1e-4,
            batch_size=256, patience=10, verbose=True, seed=0):
        torch.manual_seed(seed)
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        Xv, yv = torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_state, bad = float("inf"), None, 0
        for epoch in range(1, epochs + 1):
            self.net.train()
            perm = torch.randperm(len(Xt))
            total = 0.0
            for s in range(0, len(Xt), batch_size):
                idx = perm[s:s + batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx]).squeeze(1), yt[idx])
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            self.net.eval()
            with torch.no_grad():
                vloss = float(loss_fn(self.net(Xv).squeeze(1), yv))
            self.history["train_loss"].append(total / len(Xt))
            self.history["val_loss"].append(vloss)
            if vloss < best - 1e-5:
                best, best_state, bad = vloss, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
            if verbose and (epoch % 5 == 0 or epoch == 1):
                print(f"    epoch {epoch:3d} | train {self.history['train_loss'][-1]:.4f} | val {vloss:.4f}")
            if bad >= patience:
                if verbose:
                    print(f"    dừng sớm ở epoch {epoch} (val không cải thiện {patience} epoch)")
                break
        self.net.load_state_dict(best_state)
        self.best_epoch = int(np.argmin(self.history["val_loss"])) + 1
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.net.eval()
        z = self.net(torch.tensor(np.asarray(X), dtype=torch.float32)).squeeze(1)
        return torch.sigmoid(z).numpy().astype(np.float64)

    def to_dict(self):
        return {"d_in": self.d_in, "hidden": self.hidden, "dropout": self.dropout,
                "state": self.net.state_dict(), "history": self.history}

    @staticmethod
    def from_dict(d):
        m = MLPClassifier(d["d_in"], d["hidden"], d["dropout"])
        m.net.load_state_dict(d["state"])
        m.history = d.get("history", m.history)
        m.net.eval()
        return m
