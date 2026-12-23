"""Đọc dữ liệu, chia tập train/val/test (có phân tầng) và mã hoá đặc trưng.

Bộ dữ liệu: lung_cancer_dataset.csv (Kaggle: mikeytracegod/lung-cancer-risk-dataset)
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "lung_cancer"
NUM_COLS = ["age", "pack_years"]
CAT_COLS = ["gender", "radon_exposure", "asbestos_exposure", "secondhand_smoke_exposure",
            "copd_diagnosis", "alcohol_consumption", "family_history"]
FEATURES = NUM_COLS + CAT_COLS

# Mức đầu tiên của mỗi biến là mức "tham chiếu" khi mã hoá one-hot
LEVELS = {
    "gender": ["Female", "Male"],
    "radon_exposure": ["Low", "Medium", "High"],
    "asbestos_exposure": ["No", "Yes"],
    "secondhand_smoke_exposure": ["No", "Yes"],
    "copd_diagnosis": ["No", "Yes"],
    "alcohol_consumption": ["None", "Moderate", "Heavy"],
    "family_history": ["No", "Yes"],
}

VI_NAME = {
    "age": "Tuổi", "pack_years": "Số gói-năm hút thuốc",
    "gender": "Giới tính", "radon_exposure": "Phơi nhiễm radon",
    "asbestos_exposure": "Tiếp xúc amiăng", "secondhand_smoke_exposure": "Khói thuốc thụ động",
    "copd_diagnosis": "Bệnh phổi tắc nghẽn (COPD)", "alcohol_consumption": "Uống rượu",
    "family_history": "Tiền sử gia đình",
}
VI_VALUE = {"Yes": "Có", "No": "Không", "Low": "Thấp", "Medium": "Trung bình", "High": "Cao",
            "None": "Không uống", "Moderate": "Vừa phải", "Heavy": "Nhiều",
            "Male": "Nam", "Female": "Nữ"}


def load_dataset(path):
    """Đọc CSV -> (X: DataFrame các đặc trưng, y: mảng 0/1, 1 = có ung thư phổi).

    LƯU Ý: alcohol_consumption có giá trị chữ 'None' (= không uống rượu). Pandas mặc định
    coi 'None' là dữ liệu thiếu (NaN) và làm mất 1/3 số dòng của cột này, nên phải đặt
    keep_default_na=False.
    """
    df = pd.read_csv(path, keep_default_na=False)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"File thiếu các cột: {sorted(missing)}")
    for c in CAT_COLS:
        bad = set(df[c].unique()) - set(LEVELS[c])
        if bad:
            raise ValueError(f"Cột {c} có giá trị lạ: {bad}")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="raise")
    y = (df[TARGET] == "Yes").astype(np.int64).to_numpy()
    return df[FEATURES].reset_index(drop=True), y


def stratified_split(y, fractions=(0.7, 0.15, 0.15), seed=42):
    """Chia chỉ số thành train/val/test, giữ nguyên tỉ lệ lớp ở mỗi tập (tự cài đặt)."""
    rng = np.random.default_rng(seed)
    parts = [[] for _ in fractions]
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        cuts = np.cumsum([int(round(f * len(idx))) for f in fractions[:-1]])
        for part, chunk in zip(parts, np.split(idx, cuts)):
            part.append(chunk)
    return [np.sort(np.concatenate(p)) for p in parts]


class Preprocessor:
    """Học các tham số từ TẬP TRAIN (không nhìn tập test) rồi áp dụng cho mọi tập.

    - transform_dense: số -> chuẩn hoá z-score; phân loại -> one-hot   (cho Logistic Regression, MLP)
    - transform_cat  : số -> chia khoảng theo phân vị; phân loại -> chỉ số nguyên (cho Naive Bayes)
    - transform_num  : hai cột số gốc (cho Naive Bayes dạng Gaussian)
    """

    def __init__(self, n_bins=5):
        self.n_bins = n_bins

    def fit(self, X):
        self.mean_ = {c: float(X[c].mean()) for c in NUM_COLS}
        self.std_ = {c: float(X[c].std()) or 1.0 for c in NUM_COLS}
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.bin_edges_ = {c: np.unique(np.quantile(X[c].to_numpy(float), qs)) for c in NUM_COLS}

        self.dense_names, self.dense_groups = list(NUM_COLS), {c: [i] for i, c in enumerate(NUM_COLS)}
        for c in CAT_COLS:
            cols = []
            for lv in LEVELS[c][1:]:
                cols.append(len(self.dense_names))
                self.dense_names.append(f"{c}={lv}")
            self.dense_groups[c] = cols
        self.dense_mean_ = self.transform_dense(X).mean(axis=0)
        return self

    # --- dạng dày (dense) ---
    def transform_dense(self, X):
        cols = [((X[c].to_numpy(float) - self.mean_[c]) / self.std_[c]) for c in NUM_COLS]
        for c in CAT_COLS:
            v = X[c].to_numpy()
            for lv in LEVELS[c][1:]:
                cols.append((v == lv).astype(float))
        return np.stack(cols, axis=1).astype(np.float32)

    # --- dạng rời rạc cho Naive Bayes ---
    def transform_cat(self, X):
        cols = [np.digitize(X[c].to_numpy(float), self.bin_edges_[c]) for c in NUM_COLS]
        for c in CAT_COLS:
            lookup = {lv: i for i, lv in enumerate(LEVELS[c])}
            cols.append(np.array([lookup[v] for v in X[c].to_numpy()]))
        return np.stack(cols, axis=1).astype(np.int64)

    def transform_num(self, X):
        return X[NUM_COLS].to_numpy(float)

    @property
    def n_values(self):
        return [len(self.bin_edges_[c]) + 1 for c in NUM_COLS] + [len(LEVELS[c]) for c in CAT_COLS]

    def value_labels(self):
        """Nhãn dễ đọc cho từng giá trị rời rạc của từng đặc trưng."""
        out = {}
        for c in NUM_COLS:
            e = self.bin_edges_[c]
            fmt = (lambda v: f"{v:.0f}") if c == "age" else (lambda v: f"{v:.1f}")
            labs = [f"≤ {fmt(e[0])}"] + [f"{fmt(a)}–{fmt(b)}" for a, b in zip(e[:-1], e[1:])] + [f"> {fmt(e[-1])}"]
            out[c] = labs
        for c in CAT_COLS:
            out[c] = list(LEVELS[c])
        return out

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
