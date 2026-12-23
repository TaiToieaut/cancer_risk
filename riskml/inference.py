"""Dự đoán nguy cơ cho MỘT hồ sơ mới + giải thích các yếu tố đóng góp (dùng chung cho predict.py và app.py)."""
import numpy as np
import pandas as pd

from .bundle import MODEL_NAMES
from .importance import logreg_contributions
from .preprocess import CAT_COLS, FEATURES, LEVELS, NUM_COLS, VI_NAME, VI_VALUE

DISCLAIMER = ("Kết quả chỉ mang tính tham khảo trong học tập, KHÔNG phải chẩn đoán y khoa "
              "và không thay thế ý kiến của bác sĩ.")


def validate_record(rec):
    """Kiểm tra hồ sơ nhập vào; trả về DataFrame 1 dòng đúng thứ tự cột."""
    missing = [c for c in FEATURES if c not in rec]
    if missing:
        raise ValueError(f"Thiếu các trường: {missing}")
    for c in CAT_COLS:
        if rec[c] not in LEVELS[c]:
            raise ValueError(f"{c} phải thuộc {LEVELS[c]}, nhận được: {rec[c]!r}")
    for c in NUM_COLS:
        rec[c] = float(rec[c])
    if not 0 <= rec["age"] <= 120:
        raise ValueError("Tuổi phải trong khoảng 0-120")
    if rec["pack_years"] < 0:
        raise ValueError("pack_years không được âm")
    return pd.DataFrame([{c: rec[c] for c in FEATURES}])


def explain_naive_bayes(bundle, df):
    """Mỗi yếu tố 'bỏ phiếu' bao nhiêu: ln P(giá trị|có bệnh) - ln P(giá trị|không). > 0 nghiêng về có bệnh."""
    nb, pre = bundle.models["naive_bayes"], bundle.pre
    x = pre.transform_cat(df)[0]
    llr = nb.log_likelihood_ratio()
    labels = pre.value_labels()
    out = {}
    for j, c in enumerate(FEATURES):
        lab = VI_VALUE.get(labels[c][x[j]], labels[c][x[j]])
        out[c] = {"value": lab, "llr": float(llr[j][x[j]])}
    prior = float(nb.log_prior_[1] - nb.log_prior_[0])
    return prior, out


def predict_patient(bundle, rec, model="naive_bayes", threshold_kind="recall"):
    df = validate_record(dict(rec))
    probs = {k: float(bundle.proba(k, df)[0]) for k in bundle.models}
    thr = bundle.thresholds[model][threshold_kind]
    prior, nb_expl = explain_naive_bayes(bundle, df)
    lr_expl = logreg_contributions(bundle.models["logreg"], bundle.pre, df)
    return {
        "model": model, "probability": probs[model], "threshold": thr, "is_high": probs[model] >= thr,
        "base_rate": bundle.meta.get("base_rate"), "all_probs": probs,
        "nb_prior_logodds": prior, "nb_explain": nb_expl, "lr_explain": lr_expl,
    }
