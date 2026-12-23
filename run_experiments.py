"""Chạy toàn bộ quy trình: EDA -> chia dữ liệu -> huấn luyện -> đánh giá -> thí nghiệm đối chứng
-> phân tích yếu tố ảnh hưởng -> lưu mô hình + biểu đồ + bảng kết quả vào thư mục outputs/.

    python run_experiments.py --data data/lung_cancer_dataset.csv
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from riskml.bundle import MODEL_NAMES, Bundle  # noqa: E402
from riskml.importance import nb_llr_table, permutation_importance, risk_table  # noqa: E402
from riskml.logreg import LogisticRegressionGD  # noqa: E402
from riskml.metrics import (confusion_matrix, log_loss, report, roc_auc, roc_curve,  # noqa: E402
                            threshold_for_recall)
from riskml.mlp import MLPClassifier  # noqa: E402
from riskml.naive_bayes import NaiveBayes  # noqa: E402
from riskml.preprocess import (CAT_COLS, FEATURES, NUM_COLS, VI_NAME, Preprocessor,  # noqa: E402
                               load_dataset, stratified_split)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                        for v in r) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/lung_cancer_dataset.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target_recall", type=float, default=0.90)
    ap.add_argument("--mlp_epochs", type=int, default=100)
    ap.add_argument("--skip_baselines", action="store_true", help="bỏ qua scikit-learn (RandomForest...)")
    ap.add_argument("--quick", action="store_true", help="chạy nhanh (bỏ các thí nghiệm phụ)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(a.seed)
    summary = []                      # nội dung summary.md

    # ------------------------------------------------------------------ 1. EDA
    print("\n[1] Khảo sát dữ liệu")
    X, y = load_dataset(a.data)
    base_rate = float(y.mean())
    print(f"    {len(X)} hồ sơ, {X.shape[1]} đặc trưng | tỉ lệ có ung thư phổi: {base_rate:.1%}")
    print(f"    dòng trùng: {int(X.duplicated().sum())} | ô thiếu: {int(X.isna().sum().sum())}")
    summary.append(f"# Kết quả thực nghiệm\n\n## 1. Dữ liệu\n\n- Số hồ sơ: **{len(X):,}**, số đặc trưng: **{X.shape[1]}** "
                   f"({len(NUM_COLS)} số, {len(CAT_COLS)} phân loại)\n"
                   f"- Tỉ lệ có ung thư phổi: **{base_rate:.1%}** (lệch lớp nhẹ -> Accuracy đơn thuần dễ gây hiểu nhầm)\n"
                   f"- Dòng trùng: {int(X.duplicated().sum())}, ô thiếu: {int(X.isna().sum().sum())} "
                   f"(giá trị 'None' của cột uống rượu là mức 'không uống', không phải dữ liệu thiếu)\n")

    tr, va, te = stratified_split(y, seed=a.seed)
    Xtr, Xva, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[va].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yva, yte = y[tr], y[va], y[te]
    print(f"    chia 70/15/15 phân tầng: train {len(tr)} | val {len(va)} | test {len(te)}")
    summary.append(f"- Chia phân tầng 70/15/15: train {len(tr):,} | validation {len(va):,} | test {len(te):,}\n")

    pre = Preprocessor(n_bins=5).fit(Xtr)                  # chỉ học từ tập train
    rt = risk_table(Xtr, ytr, pre)
    rt.to_csv(out / "risk_table.csv", index=False)
    fig, axes = plt.subplots(3, 3, figsize=(13, 9))
    for ax, c in zip(axes.ravel(), FEATURES):
        d = rt[rt.feature == c]
        ax.bar(range(len(d)), d.cancer_rate * 100, color="#4C78A8")
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(d.value, rotation=25, fontsize=8)
        ax.axhline(base_rate * 100, color="crimson", ls="--", lw=1)
        ax.set_title(VI_NAME[c], fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_ylabel("% có ung thư")
    plt.suptitle("Tỉ lệ ung thư phổi theo từng yếu tố (đường đỏ = tỉ lệ chung, tập train)")
    plt.tight_layout()
    plt.savefig(out / "fig_eda_risk.png", dpi=130)
    plt.close()

    Xd = {k: pre.transform_dense(v) for k, v in (("tr", Xtr), ("va", Xva), ("te", Xte))}

    # ------------------------------------------------------------------ 2. Huấn luyện
    print("\n[2] Huấn luyện các mô hình")
    models, times = {}, {}
    t0 = time.time()
    models["naive_bayes"] = NaiveBayes(alpha=1.0).fit(pre.transform_cat(Xtr), ytr, pre.n_values)
    times["naive_bayes"] = time.time() - t0
    t0 = time.time()
    models["naive_bayes_gauss"] = NaiveBayes(alpha=1.0).fit(
        pre.transform_cat(Xtr)[:, len(NUM_COLS):], ytr, pre.n_values[len(NUM_COLS):], X_num=pre.transform_num(Xtr))
    times["naive_bayes_gauss"] = time.time() - t0
    print("  - Naive Bayes: xong")
    t0 = time.time()
    models["logreg"] = LogisticRegressionGD(seed=a.seed).fit(Xd["tr"], ytr, Xd["va"], yva)
    times["logreg"] = time.time() - t0
    print("  - Logistic Regression (tự cài đặt): xong")
    print("  - MLP (PyTorch):")
    t0 = time.time()
    models["mlp"] = MLPClassifier(Xd["tr"].shape[1], seed=a.seed).fit(
        Xd["tr"], ytr, Xd["va"], yva, epochs=a.mlp_epochs, seed=a.seed)
    times["mlp"] = time.time() - t0

    thresholds = {}
    bundle = Bundle(pre, models, thresholds)
    proba_va = {k: bundle.proba(k, Xva) for k in models}
    proba_te = {k: bundle.proba(k, Xte) for k in models}
    display = dict(MODEL_NAMES)

    if not a.skip_baselines:
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.linear_model import LogisticRegression
            t0 = time.time()
            rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=a.seed)
            rf.fit(Xd["tr"], ytr)
            proba_va["rf"], proba_te["rf"] = rf.predict_proba(Xd["va"])[:, 1], rf.predict_proba(Xd["te"])[:, 1]
            display["rf"] = "[Đối chứng] Random Forest (sklearn)"
            skl = LogisticRegression(max_iter=1000).fit(Xd["tr"], ytr)
            proba_va["sk_lr"], proba_te["sk_lr"] = skl.predict_proba(Xd["va"])[:, 1], skl.predict_proba(Xd["te"])[:, 1]
            display["sk_lr"] = "[Đối chứng] Logistic Regression (sklearn)"
            print(f"  - Baseline sklearn: xong ({time.time() - t0:.0f}s)")
        except ImportError:
            print("  - (không có scikit-learn: bỏ qua mô hình đối chứng)")
    proba_va["majority"] = np.full(len(yva), ytr.mean())
    proba_te["majority"] = np.full(len(yte), ytr.mean())
    display["majority"] = "[Đối chứng] Luôn đoán 'có ung thư'"

    # ------------------------------------------------------------------ 3. Đánh giá
    print("\n[3] Đánh giá trên tập TEST")
    rows = []
    for k in proba_te:
        thr_r = threshold_for_recall(yva, proba_va[k], a.target_recall) if k != "majority" else 0.5
        thresholds[k] = {"default": 0.5, "recall": thr_r}
        r05, rR = report(yte, proba_te[k], 0.5), report(yte, proba_te[k], thr_r)
        rows.append({"model": display[k], "AUC": roc_auc(yte, proba_te[k]), "LogLoss": log_loss(yte, proba_te[k]),
                     "Acc@0.5": r05["accuracy"], "Prec@0.5": r05["precision"], "Rec@0.5": r05["recall"], "F1@0.5": r05["f1"],
                     f"thr(R≥{a.target_recall:.0%})": thr_r, "Acc@R": rR["accuracy"], "Prec@R": rR["precision"],
                     "Rec@R": rR["recall"], "Spec@R": rR["specificity"], "F1@R": rR["f1"], "_key": k})
    res = pd.DataFrame(rows)
    res.drop(columns="_key").to_csv(out / "metrics_test.csv", index=False)

    # ============================================================
    # XUẤT CONFUSION MATRIX CHO TỪNG MÔ HÌNH
    # ============================================================
    cm_rows = []
    for k in proba_te:
        # Ngưỡng 0.5 mặc định
        pred05 = (proba_te[k] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred05)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        accuracy  = (tp + tn) / (tp + tn + fp + fn)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # Ngưỡng Recall ưu tiên (đã tính trong thresholds[k]["recall"])
        thr_r = thresholds[k]["recall"]
        predR = (proba_te[k] >= thr_r).astype(int)
        tnR, fpR, fnR, tpR = confusion_matrix(yte, predR)

        cm_rows.append({
            "model": display[k],
            "TN@0.5": int(tn), "FP@0.5": int(fp), "FN@0.5": int(fn), "TP@0.5": int(tp),
            "Acc@0.5": round(accuracy, 4), "Prec@0.5": round(precision, 4),
            "Rec@0.5": round(recall, 4), "Spec@0.5": round(specificity, 4), "F1@0.5": round(f1, 4),
            "thr(R)": round(thr_r, 4),
            "TN@R": int(tnR), "FP@R": int(fpR), "FN@R": int(fnR), "TP@R": int(tpR),
        })

    cm_df = pd.DataFrame(cm_rows)
    cm_df.to_csv(out / "confusion_matrix.csv", index=False)
    print("\n    Confusion Matrix đã lưu vào confusion_matrix.csv")
    print(cm_df[["model", "TN@0.5", "FP@0.5", "FN@0.5", "TP@0.5", "Rec@0.5", "Spec@0.5"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))

    show = res.drop(columns="_key")
    print(show[["model", "AUC", "Acc@0.5", "Rec@0.5", "Prec@0.5", "F1@0.5"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n    Tại ngưỡng chọn trên validation để Recall ≥ {a.target_recall:.0%}:")
    print(show[["model", f"thr(R≥{a.target_recall:.0%})", "Acc@R", "Prec@R", "Rec@R", "Spec@R", "F1@R"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))

    main_keys = ["naive_bayes", "naive_bayes_gauss", "logreg", "mlp"]
    best = max(main_keys, key=lambda k: roc_auc(yva, proba_va[k]))
    print(f"\n    Mô hình tốt nhất theo AUC trên validation: {display[best]}")
    summary.append("\n## 2. Kết quả trên tập test\n\n" + md_table(show[["model", "AUC", "Acc@0.5", "Prec@0.5", "Rec@0.5", "F1@0.5"]]) +
                   f"\n\nNgưỡng được chọn trên tập **validation** sao cho Recall ≥ {a.target_recall:.0%}, rồi áp dụng cho test:\n\n" +
                   md_table(show[["model", f"thr(R≥{a.target_recall:.0%})", "Acc@R", "Prec@R", "Rec@R", "Spec@R", "F1@R"]]) +
                   f"\n\nMô hình tốt nhất theo AUC trên validation: **{display[best]}**.\n")

    # Biểu đồ ROC
    plt.figure(figsize=(6.2, 5.6))
    for k in proba_te:
        if k == "majority":
            continue
        fpr, tpr, _ = roc_curve(yte, proba_te[k])
        plt.plot(fpr, tpr, lw=2 if k in main_keys else 1, ls="-" if k in main_keys else "--",
                 label=f"{display[k]} (AUC={roc_auc(yte, proba_te[k]):.3f})")
    plt.plot([0, 1], [0, 1], "k:", label="Đoán ngẫu nhiên")
    plt.xlabel("Tỉ lệ dương tính giả (FPR)")
    plt.ylabel("Recall (TPR)")
    plt.title("Đường ROC trên tập test")
    plt.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.savefig(out / "fig_roc.png", dpi=130)
    plt.close()

    # Ma trận nhầm lẫn tại ngưỡng Recall
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, k in zip(axes, ["naive_bayes", "logreg", "mlp"]):
        tn, fp, fn, tp = confusion_matrix(yte, (proba_te[k] >= thresholds[k]["recall"]).astype(int))
        cm = np.array([[tn, fp], [fn, tp]])
        ax.imshow(cm, cmap="Blues")
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Dự đoán: Không", "Dự đoán: Có"]); ax.set_yticklabels(["Thực: Không", "Thực: Có"])
        ax.set_title(f"{display[k].split('(')[0].strip()}\nngưỡng={thresholds[k]['recall']:.2f}", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "fig_confusion.png", dpi=130)
    plt.close()

    # Đường cong huấn luyện
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    h = models["logreg"].history
    ax[0].plot(h["train_loss"], label="train"); ax[0].plot(h["val_loss"], label="validation")
    ax[0].set_title("Hồi quy logistic - loss theo epoch"); ax[0].set_xlabel("epoch"); ax[0].legend()
    h = models["mlp"].history
    ax[1].plot(h["train_loss"], label="train"); ax[1].plot(h["val_loss"], label="validation")
    ax[1].axvline(models["mlp"].best_epoch - 1, color="gray", ls=":", label="epoch tốt nhất")
    ax[1].set_title("MLP - loss theo epoch"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(out / "fig_training_curves.png", dpi=130)
    plt.close()

    # Đánh đổi theo ngưỡng (mô hình tốt nhất, trên validation)
    ths = np.linspace(0.05, 0.95, 91)
    R = [report(yva, proba_va[best], t) for t in ths]
    plt.figure(figsize=(6.5, 4.2))
    for key, lab in (("recall", "Recall"), ("precision", "Precision"), ("specificity", "Specificity"), ("f1", "F1")):
        plt.plot(ths, [r[key] for r in R], label=lab)
    plt.axvline(thresholds[best]["recall"], color="k", ls=":", label=f"ngưỡng chọn ({thresholds[best]['recall']:.2f})")
    plt.xlabel("Ngưỡng quyết định"); plt.title(f"Đánh đổi theo ngưỡng - {display[best]} (validation)", fontsize=9)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "fig_threshold.png", dpi=130)
    plt.close()

    # ------------------------------------------------------------------ 4. Thí nghiệm đối chứng
    if not a.quick:
        print("\n[4] Thí nghiệm đối chứng")
        rng = np.random.default_rng(a.seed)
        Xc_tr, Xc_te = pre.transform_cat(Xtr), pre.transform_cat(Xte)
        lap = []
        for n in (20, 50, 100, 500, 5000, len(ytr)):
            for alpha in (0.0, 1.0):
                aucs, stuck, accs = [], [], []
                for rep in range(1 if n == len(ytr) else 10):
                    idx = rng.choice(len(ytr), n, replace=False) if n < len(ytr) else np.arange(len(ytr))
                    if len(np.unique(ytr[idx])) < 2:
                        continue
                    m = NaiveBayes(alpha).fit(Xc_tr[idx], ytr[idx], pre.n_values)
                    p = m.predict_proba(Xc_te)[:, 1]
                    aucs.append(roc_auc(yte, p)); accs.append(((p >= 0.5) == yte).mean())
                    stuck.append(m.n_undetermined(Xc_te) / len(yte))
                lap.append({"n_train": n, "alpha": alpha, "AUC": np.mean(aucs), "Accuracy": np.mean(accs),
                            "%mẫu_test_bế_tắc(P=0)": 100 * np.mean(stuck)})
        lap = pd.DataFrame(lap)
        lap.to_csv(out / "exp_laplace.csv", index=False)
        print("  (a) Làm trơn Laplace khi dữ liệu huấn luyện ít:")
        print(lap.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        summary.append("\n## 3. Thí nghiệm đối chứng\n\n### (a) Làm trơn Laplace khi dữ liệu huấn luyện ít (Naive Bayes)\n\n"
                       "'Bế tắc' = mẫu test mà mọi lớp đều có xác suất 0 (chỉ xảy ra khi α = 0).\n\n" + md_table(lap, "{:.3f}"))

        binrows = []
        for nb_ in (2, 3, 5, 8, 10, 20):
            p2 = Preprocessor(n_bins=nb_).fit(Xtr)
            m = NaiveBayes(1.0).fit(p2.transform_cat(Xtr), ytr, p2.n_values)
            binrows.append({"n_bins": nb_, "AUC_val": roc_auc(yva, m.predict_proba(p2.transform_cat(Xva))[:, 1]),
                            "AUC_test": roc_auc(yte, m.predict_proba(p2.transform_cat(Xte))[:, 1])})
        binrows.append({"n_bins": "Gaussian", "AUC_val": roc_auc(yva, proba_va["naive_bayes_gauss"]),
                        "AUC_test": roc_auc(yte, proba_te["naive_bayes_gauss"])})
        binrows = pd.DataFrame(binrows)
        binrows.to_csv(out / "exp_bins.csv", index=False)
        print("\n  (b) Cách xử lý biến số của Naive Bayes:")
        print(binrows.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        summary.append("\n### (b) Cách xử lý biến số liên tục trong Naive Bayes (số khoảng chia so với Gaussian)\n\n" +
                       md_table(binrows))

        arch = []
        print("\n  (c) Kiến trúc MLP:")
        for hidden, drop in (((16,), 0.0), ((64, 32), 0.2), ((128, 64, 32), 0.3)):
            m = MLPClassifier(Xd["tr"].shape[1], hidden, drop, seed=a.seed).fit(
                Xd["tr"], ytr, Xd["va"], yva, epochs=a.mlp_epochs, verbose=False, seed=a.seed)
            arch.append({"hidden": str(hidden), "dropout": drop, "params": sum(p.numel() for p in m.net.parameters()),
                         "best_epoch": m.best_epoch, "AUC_val": roc_auc(yva, m.predict_proba(Xd["va"])),
                         "AUC_test": roc_auc(yte, m.predict_proba(Xd["te"]))})
        arch = pd.DataFrame(arch)
        arch.to_csv(out / "exp_mlp_arch.csv", index=False)
        print(arch.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        summary.append("\n### (c) Kiến trúc MLP\n\n" + md_table(arch))

    # ------------------------------------------------------------------ 5. Yếu tố ảnh hưởng
    print("\n[5] Phân tích yếu tố ảnh hưởng (permutation importance trên tập test)")
    imp = None
    for k in ("naive_bayes", "logreg", "mlp"):
        d = permutation_importance(lambda df, kk=k: bundle.proba(kk, df), Xte, yte, n_repeats=5, seed=a.seed)
        d = d.set_index("feature")
        imp = d[["name_vi"]].copy() if imp is None else imp
        imp[f"{k}"] = d["auc_drop_mean"]
        imp[f"{k}_std"] = d["auc_drop_std"]
    imp["mean_drop"] = imp[["naive_bayes", "logreg", "mlp"]].mean(axis=1)
    imp = imp.sort_values("mean_drop", ascending=False)
    imp.to_csv(out / "importance_permutation.csv")
    print(imp[["name_vi", "naive_bayes", "logreg", "mlp", "mean_drop"]].to_string(float_format=lambda v: f"{v:.4f}"))

    fig, ax = plt.subplots(figsize=(8, 5))
    order = imp.index[::-1]
    yy = np.arange(len(order))
    for off, (k, col) in zip((-0.27, 0, 0.27), (("naive_bayes", "#4C78A8"), ("logreg", "#F58518"), ("mlp", "#54A24B"))):
        ax.barh(yy + off, imp.loc[order, k], height=0.26, xerr=imp.loc[order, k + "_std"], label=MODEL_NAMES[k], color=col)
    ax.set_yticks(yy); ax.set_yticklabels([VI_NAME[c] for c in order])
    ax.set_xlabel("AUC giảm khi xáo trộn yếu tố đó (càng lớn càng quan trọng)")
    ax.set_title("Mức độ ảnh hưởng của từng yếu tố (tập test)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "fig_importance.png", dpi=130)
    plt.close()

    llr = nb_llr_table(models["naive_bayes"], pre)
    llr["name_vi"] = llr.feature.map(VI_NAME)
    llr.to_csv(out / "nb_llr.csv", index=False)
    d = llr.assign(label=llr.name_vi + ": " + llr.value.astype(str)).sort_values("llr")
    d = pd.concat([d.head(8), d.tail(8)])
    plt.figure(figsize=(8, 5.5))
    plt.barh(d.label, d.llr, color=["#E45756" if v > 0 else "#4C78A8" for v in d.llr])
    plt.axvline(0, color="k", lw=0.8)
    plt.xlabel("ln [ P(giá trị | có ung thư) / P(giá trị | không) ]   (> 0: nghiêng về có bệnh)")
    plt.title("Naive Bayes: các giá trị nghiêng mạnh nhất về mỗi phía")
    plt.tight_layout()
    plt.savefig(out / "fig_nb_llr.png", dpi=130)
    plt.close()

    coefs = pd.DataFrame({"feature": pre.dense_names, "weight": models["logreg"].w})
    coefs["odds_ratio"] = np.exp(coefs.weight)
    coefs.to_csv(out / "logreg_coefficients.csv", index=False)
    top = imp.reset_index()
    summary.append("\n## 4. Yếu tố ảnh hưởng (permutation importance, AUC giảm khi xáo trộn yếu tố)\n\n" +
                   md_table(top[["name_vi", "naive_bayes", "logreg", "mlp", "mean_drop"]].rename(
                       columns={"name_vi": "Yếu tố", "naive_bayes": "Naive Bayes", "logreg": "Logistic Reg.",
                                "mlp": "MLP", "mean_drop": "Trung bình"})))

    # ------------------------------------------------------------------ 6. Lưu
    bundle.thresholds = thresholds
    bundle.meta = {"base_rate": base_rate, "n_train": int(len(tr)), "target_recall": a.target_recall,
                   "best_model": best, "test_auc": {k: roc_auc(yte, proba_te[k]) for k in proba_te},
                   "test_recall_at_thr": {k: report(yte, proba_te[k], thresholds[k]["recall"])["recall"] for k in proba_te},
                   "train_seconds": times}
    bundle.save(out / "models")
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"\nĐã lưu mô hình, bảng và biểu đồ vào: {out}/  (xem summary.md)")


if __name__ == "__main__":
    main()