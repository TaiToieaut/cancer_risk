"""Đóng gói toàn bộ mô hình đã huấn luyện (tiền xử lý + các mô hình + ngưỡng) để dùng lại khi dự đoán."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .mlp import MLPClassifier
from .preprocess import FEATURES, NUM_COLS, Preprocessor

MODEL_NAMES = {
    "naive_bayes": "Naive Bayes (rời rạc hoá, Laplace)",
    "naive_bayes_gauss": "Naive Bayes (Gaussian cho biến số)",
    "logreg": "Hồi quy logistic (tự cài đặt)",
    "mlp": "Mạng nơ-ron MLP (PyTorch)",
}


class Bundle:
    def __init__(self, pre, models, thresholds, meta=None):
        self.pre, self.models, self.thresholds, self.meta = pre, models, thresholds, meta or {}

    def proba(self, name, X):
        """X: DataFrame có đủ các cột FEATURES -> xác suất có ung thư phổi."""
        m = self.models[name]
        if name == "naive_bayes":
            return m.predict_proba(self.pre.transform_cat(X))[:, 1]
        if name == "naive_bayes_gauss":
            return m.predict_proba(self.pre.transform_cat(X)[:, len(NUM_COLS):], self.pre.transform_num(X))[:, 1]
        return m.predict_proba(self.pre.transform_dense(X))

    def save(self, d):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        self.pre.save(d / "preprocessor.pkl")
        with open(d / "classical_models.pkl", "wb") as f:
            pickle.dump({k: v for k, v in self.models.items() if k != "mlp"}, f)
        torch.save(self.models["mlp"].to_dict(), d / "mlp.pt")
        (d / "thresholds.json").write_text(json.dumps(self.thresholds, indent=2))
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False))

    @staticmethod
    def load(d):
        d = Path(d)
        pre = Preprocessor.load(d / "preprocessor.pkl")
        with open(d / "classical_models.pkl", "rb") as f:
            models = pickle.load(f)
        models["mlp"] = MLPClassifier.from_dict(torch.load(d / "mlp.pt", weights_only=False))
        thresholds = json.loads((d / "thresholds.json").read_text())
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        return Bundle(pre, models, thresholds, meta)
