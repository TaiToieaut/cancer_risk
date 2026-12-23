"""Các chỉ số đánh giá phân loại nhị phân, tự cài đặt (không dùng sklearn.metrics).

Quy ước: lớp 1 = "có ung thư phổi" (lớp dương).
  Recall (độ nhạy)   = TP / (TP + FN)   -> trong số người thật sự có bệnh, mô hình phát hiện được bao nhiêu
  Precision          = TP / (TP + FP)   -> trong số bị cảnh báo có bệnh, bao nhiêu đúng
  Specificity        = TN / (TN + FP)
  ROC-AUC            = xác suất mô hình chấm điểm một ca dương cao hơn một ca âm ngẫu nhiên
Trong y tế, bỏ sót người bệnh (FN) nguy hiểm hơn cảnh báo nhầm (FP) nên ta theo dõi Recall đặc biệt kỹ.
"""
import numpy as np


def confusion_matrix(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return tn, fp, fn, tp


def report(y, p, threshold=0.5):
    tn, fp, fn, tp = confusion_matrix(y, (np.asarray(p) >= threshold).astype(int))
    div = lambda a, b: a / b if b else 0.0  # noqa: E731
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "threshold": float(threshold), "accuracy": div(tp + tn, tp + tn + fp + fn),
        "precision": precision, "recall": recall, "specificity": div(tn, tn + fp),
        "f1": div(2 * precision * recall, precision + recall),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


def roc_curve(y, score):
    """Trả về (fpr, tpr, thresholds) - duyệt các ngưỡng từ cao xuống thấp."""
    y, score = np.asarray(y), np.asarray(score)
    order = np.argsort(-score, kind="mergesort")
    y_s, s_s = y[order], score[order]
    distinct = np.where(np.diff(s_s))[0]
    idx = np.r_[distinct, len(y_s) - 1]
    tps = np.cumsum(y_s)[idx]
    fps = 1 + idx - tps
    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)
    return np.r_[0.0, fpr], np.r_[0.0, tpr], np.r_[s_s[0] + 1e-9, s_s[idx]]


def roc_auc(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))


def log_loss(y, p):
    p = np.clip(np.asarray(p), 1e-12, 1 - 1e-12)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def threshold_for_recall(y, p, target_recall=0.9):
    """Ngưỡng LỚN NHẤT vẫn đạt Recall >= target (chọn trên tập validation)."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target_recall)[0]
    return float(thr[ok[0]]) if len(ok) else float(thr[-1])
