"""Phân tích yếu tố ảnh hưởng: mô hình dựa vào yếu tố nào nhiều nhất?

1. risk_table            : tỉ lệ ung thư theo từng giá trị của từng yếu tố (thống kê mô tả, không cần mô hình)
2. permutation_importance: xáo trộn ngẫu nhiên MỘT cột rồi đo AUC giảm bao nhiêu. Giảm càng nhiều thì
                           mô hình càng phụ thuộc vào yếu tố đó. Dùng được cho mọi mô hình (tự cài đặt).
3. nb_llr_table          : với Naive Bayes, ln[P(giá trị|có bệnh)/P(giá trị|không bệnh)] cho biết
                           mỗi giá trị "bỏ phiếu" nghiêng về phía nào và mạnh bao nhiêu.
4. logreg_contributions  : với hồi quy logistic, đóng góp của từng yếu tố vào log-odds của một hồ sơ.
"""
import numpy as np
import pandas as pd

from .metrics import roc_auc
from .preprocess import CAT_COLS, FEATURES, LEVELS, NUM_COLS, VI_NAME, VI_VALUE


def risk_table(X, y, pre=None, n_bins=5):
    rows = []
    for c in FEATURES:
        if c in NUM_COLS:
            edges = pre.bin_edges_[c] if pre is not None else np.quantile(X[c], np.linspace(0, 1, n_bins + 1)[1:-1])
            labels = pre.value_labels()[c] if pre is not None else None
            g = np.digitize(X[c].to_numpy(float), edges)
            names = labels or [str(i) for i in range(len(edges) + 1)]
            groups = [(names[k], g == k) for k in range(len(edges) + 1)]
        else:
            groups = [(VI_VALUE.get(v, v), (X[c] == v).to_numpy()) for v in LEVELS[c]]
        for name, m in groups:
            rows.append({"feature": c, "value": name, "n": int(m.sum()), "cancer_rate": float(y[m].mean())})
    return pd.DataFrame(rows)


def permutation_importance(predict_fn, X, y, n_repeats=5, seed=0):
    """predict_fn(DataFrame) -> xác suất. Trả về DataFrame: feature, auc_drop_mean, auc_drop_std."""
    rng = np.random.default_rng(seed)
    base = roc_auc(y, predict_fn(X))
    rows = []
    for c in FEATURES:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[c] = X[c].to_numpy()[rng.permutation(len(X))]
            drops.append(base - roc_auc(y, predict_fn(Xp)))
        rows.append({"feature": c, "name_vi": VI_NAME[c],
                     "auc_drop_mean": float(np.mean(drops)), "auc_drop_std": float(np.std(drops))})
    out = pd.DataFrame(rows).sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)
    out.attrs["base_auc"] = base
    return out


def nb_llr_table(nb, pre):
    llr, labels = nb.log_likelihood_ratio(), pre.value_labels()
    rows = []
    for j, c in enumerate(FEATURES):
        for k, lab in enumerate(labels[c]):
            lab = VI_VALUE.get(lab, lab)
            rows.append({"feature": c, "value": lab, "llr": float(llr[j][k]),
                         "P(x|ung thư)": float(nb.lik_[j][1, k]), "P(x|không)": float(nb.lik_[j][0, k])})
    return pd.DataFrame(rows)


def logreg_contributions(lr, pre, X_row):
    """Đóng góp của từng yếu tố vào log-odds so với 'hồ sơ trung bình' của tập train."""
    x = pre.transform_dense(X_row)[0]
    delta = lr.w * (x - pre.dense_mean_)
    return {c: float(delta[idx].sum()) for c, idx in pre.dense_groups.items()}
