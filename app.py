"""Giao diện nhập hồ sơ và xem nguy cơ ung thư phổi + Biểu đồ phân tích
+ Phát hiện nốt phổi trên ảnh X-quang bằng YOLO.
Chạy: streamlit run app.py
(cần chạy run_experiments.py trước để có thư mục outputs/models)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from riskml.bundle import MODEL_NAMES, Bundle
from riskml.inference import DISCLAIMER, predict_patient
from riskml.preprocess import LEVELS, VI_NAME, VI_VALUE
from riskml.vision import YOLO_WEIGHTS, load_yolo, detect

# ====================== Cấu hình ======================
MODELS_DIR = Path("outputs/models")
DATA_PATH = Path("data/lung_cancer_dataset.csv")
OUTPUTS = Path("outputs")

st.set_page_config(
    page_title="Nguy cơ ung thư phổi",
    page_icon="🫁",
    layout="wide"
)


@st.cache_resource
def load_bundle():
    return Bundle.load(MODELS_DIR)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    df["lung_cancer_num"] = df["lung_cancer"].map({"Yes": 1, "No": 0})
    return df


@st.cache_resource
def load_yolo_cached():
    return load_yolo()


def show_detection(yolo, img: Image.Image, conf_thr: float, iou_thr: float):
    """Chạy YOLO trên 1 ảnh và hiển thị ảnh gốc, ảnh kết quả, bảng khung."""
    out_img, rows = detect(yolo, img, conf_thr, iou_thr)
    a, b = st.columns(2)
    a.image(img, caption="Ảnh gốc", use_column_width=True)
    b.image(out_img, caption=f"Kết quả: {len(rows)} nốt phát hiện",
            use_column_width=True)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("Không phát hiện nốt phổi nào ở ngưỡng hiện tại.")


# ====================== Kiểm tra mô hình ======================
st.title("🫁 Phân loại nguy cơ ung thư phổi")
st.warning(DISCLAIMER)

if not (MODELS_DIR / "thresholds.json").exists():
    st.error("Chưa có mô hình. Hãy chạy `python run_experiments.py` trước.")
    st.stop()

bundle = load_bundle()
meta = bundle.meta
df = load_data()

# ====================== Sidebar: chọn trang + mô hình + mục lục ======================
with st.sidebar:
    st.header("📂 Trang")
    page = st.radio(
        "Chọn trang",
        ["🔍 Dự đoán nguy cơ", "📊 Phân tích & Biểu đồ"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.header("Mô hình")
    names = list(MODEL_NAMES)
    default = names.index(meta.get("best_model", "naive_bayes"))
    model = st.selectbox(
        "Chọn mô hình dự đoán",
        names,
        index=default,
        format_func=lambda k: MODEL_NAMES[k]
    )
    kind = st.radio(
        "Ngưỡng quyết định",
        ["recall", "default"],
        format_func=lambda k: {
            "recall": f"Ưu tiên Recall ≥ {meta.get('target_recall', 0.9):.0%} (ít bỏ sót)",
            "default": "Mặc định 0.5"
        }[k]
    )
    st.caption(f"AUC trên tập test: **{meta.get('test_auc', {}).get(model, float('nan')):.3f}**")
    st.caption(
        f"Tỉ lệ có bệnh trong dữ liệu huấn luyện: **{meta.get('base_rate', 0):.1%}** "
        "(không phải tỉ lệ ngoài đời thực)"
    )

    # Mục lục chỉ hiện khi ở trang Phân tích & Biểu đồ
    if page == "📊 Phân tích & Biểu đồ":
        st.markdown("---")
        st.header("📑 Mục lục")

        st.markdown("""
        <style>
        .toc-side a {
            display: block;
            color: #ffffff;
            text-decoration: none;
            padding: 3px 0;
            font-size: 14px;
        }
        .toc-side a:hover {
            color: #ff4b4b;
            text-decoration: underline;
        }
        .toc-side a.sub {
            padding-left: 18px;
            font-size: 13px;
            color: #ffffff;
        }
        .toc-side strong {
            display: block;
            margin-top: 8px;
            margin-bottom: 2px;
            color: #ffffff;
            font-size: 14px;
        }
        </style>

        <div class="toc-side">
        <a href="#muc-1"><strong>1. Kết quả trên tập test</strong></a>
        <a href="#muc-1-1" class="sub">1.1. Bảng chỉ số tổng hợp</a>
        <a href="#muc-1-2" class="sub">1.2. So sánh AUC và F1</a>
        <a href="#muc-1-3" class="sub">1.3. So sánh Precision và Recall</a>
        <a href="#muc-1-4" class="sub">1.4. So sánh AUC thanh ngang</a>
        <a href="#muc-1-5" class="sub">1.5. Ma trận nhầm lẫn</a>
        <a href="#muc-2"><strong>2. ROC và AUC</strong></a>
        <a href="#muc-2-1" class="sub">2.1. Đường cong ROC</a>
        <a href="#muc-2-2" class="sub">2.2. Ảnh hưởng của ngưỡng</a>
        <a href="#muc-3"><strong>3. Tầm quan trọng đặc trưng</strong></a>
        <a href="#muc-4"><strong>4. Yếu tố ảnh hưởng chính</strong></a>
        <a href="#muc-4-1" class="sub">4.1. Log-Likelihood Ratio</a>
        <a href="#muc-4-2" class="sub">4.2. Hệ số Hồi quy logistic</a>
        <a href="#muc-4-3" class="sub">4.3. Tỉ lệ ung thư theo mức</a>
        <a href="#muc-5"><strong>5. Thí nghiệm đối chứng</strong></a>
        <a href="#muc-5-1" class="sub">5.1. Số bin rời rạc hoá</a>
        <a href="#muc-5-2" class="sub">5.2. Laplace smoothing</a>
        <a href="#muc-6"><strong>6. MLP: Kiến trúc và hội tụ</strong></a>
        <a href="#muc-6-1" class="sub">6.1. So sánh kiến trúc</a>
        <a href="#muc-6-2" class="sub">6.2. Đường cong hội tụ</a>
        <a href="#muc-6-3" class="sub">6.3. So sánh AUC val/test</a>
        <a href="#muc-7"><strong>7. Biểu đồ EDA</strong></a>
        <a href="#muc-7-1" class="sub">7.1. Tổng quan bốn biểu đồ</a>
        <a href="#muc-7-2" class="sub">7.2. Tỉ lệ theo yếu tố</a>
        <a href="#muc-8"><strong>8. Đánh giá Naive Bayes</strong></a>
        </div>
        """, unsafe_allow_html=True)

# ----------------------------------------------------------------
# TRANG 1: DỰ ĐOÁN
# ----------------------------------------------------------------
if page == "🔍 Dự đoán nguy cơ":
    st.subheader("Nhập thông tin hồ sơ")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider(VI_NAME["age"], 18, 100, 60)
        pack_years = st.number_input(
            VI_NAME["pack_years"] + " (gói/ngày × số năm)", 0.0, 150.0, 20.0, 1.0
        )
        gender = st.selectbox(
            VI_NAME["gender"], LEVELS["gender"], format_func=lambda v: VI_VALUE[v]
        )
    with c2:
        radon = st.selectbox(
            VI_NAME["radon_exposure"], LEVELS["radon_exposure"],
            format_func=lambda v: VI_VALUE[v]
        )
        asbestos = st.selectbox(
            VI_NAME["asbestos_exposure"], LEVELS["asbestos_exposure"],
            format_func=lambda v: VI_VALUE[v]
        )
        second = st.selectbox(
            VI_NAME["secondhand_smoke_exposure"],
            LEVELS["secondhand_smoke_exposure"],
            format_func=lambda v: VI_VALUE[v]
        )
    with c3:
        copd = st.selectbox(
            VI_NAME["copd_diagnosis"], LEVELS["copd_diagnosis"],
            format_func=lambda v: VI_VALUE[v]
        )
        alcohol = st.selectbox(
            VI_NAME["alcohol_consumption"], LEVELS["alcohol_consumption"],
            format_func=lambda v: VI_VALUE[v]
        )
        family = st.selectbox(
            VI_NAME["family_history"], LEVELS["family_history"],
            format_func=lambda v: VI_VALUE[v]
        )

    if st.button("Dự đoán nguy cơ", type="primary"):
        rec = {
            "age": age, "gender": gender, "pack_years": pack_years,
            "radon_exposure": radon, "asbestos_exposure": asbestos,
            "secondhand_smoke_exposure": second, "copd_diagnosis": copd,
            "alcohol_consumption": alcohol, "family_history": family
        }
        res = predict_patient(bundle, rec, model, kind)

        m1, m2, m3 = st.columns(3)
        m1.metric("Xác suất (theo mô hình)", f"{res['probability']:.1%}")
        m2.metric("Ngưỡng quyết định", f"{res['threshold']:.2f}")
        m3.metric("Kết luận", "NGUY CƠ CAO" if res["is_high"] else "Nguy cơ thấp")

        st.progress(min(max(res["probability"], 0.0), 1.0))

        if res["is_high"]:
            st.error("Hồ sơ này vượt ngưỡng nguy cơ của mô hình. Nên tham khảo ý kiến bác sĩ.")
        else:
            st.success("Hồ sơ này dưới ngưỡng nguy cơ của mô hình (không có nghĩa là chắc chắn không bệnh).")

        st.subheader("Yếu tố nào ảnh hưởng đến kết quả này?")
        left, right = st.columns(2)
        with left:
            st.markdown("**Naive Bayes**: mỗi yếu tố 'bỏ phiếu' (ln tỉ số hợp lý)")
            df_exp = pd.DataFrame([
                {"Yếu tố": VI_NAME[c], "Giá trị": d["value"], "Đóng góp": round(d["llr"], 3)}
                for c, d in res["nb_explain"].items()
            ]).sort_values("Đóng góp", ascending=False)
            st.dataframe(df_exp, hide_index=True)
        with right:
            st.markdown("**Hồi quy logistic**: đóng góp vào log-odds")
            s = pd.Series({VI_NAME[c]: v for c, v in res["lr_explain"].items()}).sort_values()
            st.bar_chart(s)

        with st.expander("Xác suất theo từng mô hình"):
            st.table(pd.DataFrame({
                "Mô hình": [MODEL_NAMES[k] for k in res["all_probs"]],
                "Xác suất": [f"{v:.1%}" for v in res["all_probs"].values()]
            }))

    # ============================================================
    # PHÁT HIỆN NỐT PHỔI BẰNG YOLO (webcam + tải ảnh X-quang)
    # Nằm ngoài `if st.button(...)` nên luôn hiển thị ở cuối tab 1.
    # ============================================================
    st.markdown("---")
    st.subheader("🩻 Phát hiện nốt phổi trên ảnh X-quang (YOLO)")
    st.caption("Kết quả chỉ mang tính hỗ trợ, không thay thế chẩn đoán của bác sĩ.")

    if not YOLO_WEIGHTS.exists():
        st.error(f"Không tìm thấy file trọng số: `{YOLO_WEIGHTS}`")
    else:
        try:
            yolo = load_yolo_cached()
        except Exception as e:
            st.error(f"Không nạp được mô hình YOLO: {e}")
            st.info("Thử chạy: `pip install -U ultralytics`")
            yolo = None

        if yolo is not None:
            p1, p2 = st.columns(2)
            conf_thr = p1.slider("Ngưỡng độ tin cậy (conf)", 0.05, 0.95, 0.25, 0.05)
            iou_thr = p2.slider("Ngưỡng IoU (NMS)", 0.10, 0.90, 0.45, 0.05)

            # ---------- Khung 1: camera ----------
            st.markdown("#### 📷 Nhận diện bằng camera")
            cam_img = st.camera_input("Bật camera và chụp ảnh")
            if cam_img is not None:
                show_detection(yolo, Image.open(cam_img), conf_thr, iou_thr)

            # ---------- Khung 2: tải / dán ảnh X-quang ----------
            st.markdown("#### 🖼️ Tải ảnh X-quang từ máy tính")
            st.caption("Kéo thả file, bấm Browse, hoặc dán ảnh bằng Ctrl+V vào khung tải lên.")
            up = st.file_uploader(
                "Chọn ảnh X-quang", type=["jpg", "jpeg", "png", "bmp", "webp"]
            )
            if up is not None:
                show_detection(yolo, Image.open(up), conf_thr, iou_thr)

# ----------------------------------------------------------------
# TRANG 2: PHÂN TÍCH & BIỂU ĐỒ
# ----------------------------------------------------------------
if page == "📊 Phân tích & Biểu đồ":
    st.subheader("📊 Phân tích dữ liệu & Biểu đồ")

    # ============================================================
    # MỤC 1. KẾT QUẢ TRÊN TẬP TEST
    # ============================================================
    st.markdown('<a id="muc-1"></a>', unsafe_allow_html=True)
    st.markdown("## 1. Kết quả trên tập test")

    metrics_path = OUTPUTS / "metrics_test.csv"
    metrics_df = None
    compare_df = None

    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)

        st.markdown('<a id="muc-1-1"></a>', unsafe_allow_html=True)
        st.markdown("### 1.1. Bảng chỉ số tổng hợp")
        st.dataframe(metrics_df.round(4), hide_index=True, use_container_width=True)

        compare_df = metrics_df[~metrics_df["model"].str.contains("Luôn đoán", na=False)].copy()

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown('<a id="muc-1-2"></a>', unsafe_allow_html=True)
            st.markdown("### 1.2. So sánh AUC và F1")
            fig, ax = plt.subplots(figsize=(7, 5))
            x = np.arange(len(compare_df))
            width = 0.35
            ax.bar(x - width/2, compare_df["AUC"], width, label="AUC", color="#3498db")
            ax.bar(x + width/2, compare_df["F1@0.5"], width, label="F1@0.5", color="#e67e22")
            ax.set_xticks(x)
            ax.set_xticklabels(compare_df["model"], rotation=25, ha="right", fontsize=8)
            ax.set_ylabel("Giá trị")
            ax.set_title("So sánh AUC và F1", fontsize=10)
            ax.legend(fontsize=8)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3, axis="y")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_b:
            st.markdown('<a id="muc-1-3"></a>', unsafe_allow_html=True)
            st.markdown("### 1.3. So sánh Precision và Recall")
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.bar(x - width/2, compare_df["Prec@0.5"], width, label="Precision", color="#2ecc71")
            ax.bar(x + width/2, compare_df["Rec@0.5"], width, label="Recall", color="#e74c3c")
            ax.set_xticks(x)
            ax.set_xticklabels(compare_df["model"], rotation=25, ha="right", fontsize=8)
            ax.set_ylabel("Giá trị")
            ax.set_title("So sánh Precision và Recall", fontsize=10)
            ax.legend(fontsize=8)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3, axis="y")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown('<a id="muc-1-4"></a>', unsafe_allow_html=True)
        st.markdown("### 1.4. So sánh AUC dạng thanh ngang")
        fig, ax = plt.subplots(figsize=(10, 4))
        auc_sorted = metrics_df.sort_values("AUC", ascending=True)
        colors = ["#e74c3c" if m == MODEL_NAMES[model] else "#95a5a6" for m in auc_sorted["model"]]
        ax.barh(auc_sorted["model"], auc_sorted["AUC"], color=colors)
        ax.axvline(0.5, color="black", linestyle="--", alpha=0.4, label="Random (0.5)")
        ax.set_xlabel("AUC")
        ax.set_title(f"So sánh AUC — đang chọn: {MODEL_NAMES[model]}")
        ax.legend(fontsize=8)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.warning("Chưa có metrics_test.csv. Chạy run_experiments.py trước.")

    # ============================================================
    # MỤC 1.5. MA TRẬN NHẦM LẪN (CONFUSION MATRIX)
    # ============================================================
    st.markdown('<a id="muc-1-5"></a>', unsafe_allow_html=True)
    st.markdown("### 1.5. Ma trận nhầm lẫn (Confusion Matrix)")

    cm_path = OUTPUTS / "confusion_matrix.csv"
    if cm_path.exists():
        cm_df = pd.read_csv(cm_path)

        # ----- Bảng chỉ số tổng hợp -----
        st.markdown("**Bảng chỉ số từ Confusion Matrix:**")
        st.dataframe(cm_df.round(4), hide_index=True, use_container_width=True)

        # ----- Chọn mô hình để xem chi tiết -----
        model_keys = cm_df["model"].tolist()
        default_idx = model_keys.index(MODEL_NAMES[model]) if MODEL_NAMES[model] in model_keys else 0
        selected = st.selectbox(
            "Chọn mô hình để xem chi tiết Confusion Matrix:",
            model_keys,
            index=default_idx,
            key="cm_model_select"
        )
        row = cm_df[cm_df["model"] == selected].iloc[0]

        # ----- Chọn ngưỡng -----
        threshold_kind = st.radio(
            "Chọn ngưỡng:",
            ["@0.5", "@R"],
            format_func=lambda k: {
                "@0.5": "Ngưỡng mặc định 0.5",
                "@R": f"Ngưỡng ưu tiên Recall (thr = {row['thr(R)']:.3f})"
            }[k],
            horizontal=True,
            key="cm_threshold_kind"
        )

        cm_matrix = np.array([
            [row[f"TN{threshold_kind}"], row[f"FP{threshold_kind}"]],
            [row[f"FN{threshold_kind}"], row[f"TP{threshold_kind}"]]
        ])

        col_l, col_r = st.columns([1, 1])

        with col_l:
            st.markdown(f"**Ma trận nhầm lẫn — {selected} ({threshold_kind})**")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm_matrix,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Dự đoán: Không bệnh", "Dự đoán: Có bệnh"],
                yticklabels=["Thực tế: Không bệnh", "Thực tế: Có bệnh"],
                ax=ax,
                annot_kws={"size": 14, "weight": "bold"}
            )
            ax.set_title(f"Confusion Matrix — {selected}", fontsize=11)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_r:
            st.markdown("**Giải thích các ô:**")
            st.markdown(f"""
- **TN (True Negative):** {int(row[f'TN{threshold_kind}'])} — không bệnh, dự đoán đúng là không bệnh.
- **FP (False Positive):** {int(row[f'FP{threshold_kind}'])} — không bệnh, bị dự đoán nhầm là có bệnh.
- **FN (False Negative):** {int(row[f'FN{threshold_kind}'])} — có bệnh, bị dự đoán nhầm là không bệnh (**nguy hiểm nhất**).
- **TP (True Positive):** {int(row[f'TP{threshold_kind}'])} — có bệnh, dự đoán đúng là có bệnh.
""")

            if threshold_kind == "@0.5":
                st.markdown(f"""
**Chỉ số phái sinh (ngưỡng 0.5):**

| Chỉ số | Giá trị |
|---|---|
| Accuracy | {row['Acc@0.5']:.4f} |
| Precision | {row['Prec@0.5']:.4f} |
| Recall | {row['Rec@0.5']:.4f} |
| Specificity | {row['Spec@0.5']:.4f} |
| F1 | {row['F1@0.5']:.4f} |
""")
            else:
                st.markdown(f"""
**Ngưỡng ưu tiên Recall:** `thr = {row['thr(R)']:.4f}`

Ở ngưỡng này, số **FN giảm xuống** (ít bỏ sót bệnh nhân hơn), nhưng **FP tăng lên**
(nhiều người không bệnh bị dự đoán nhầm là có bệnh). Đây là đánh đổi phù hợp trong
bài toán sàng lọc y tế.
""")

        # ----- So sánh Confusion Matrix giữa các mô hình -----
        st.markdown("**So sánh TP / FN / FP / TN giữa các mô hình (ngưỡng 0.5):**")
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(cm_df))
        width = 0.2
        ax.bar(x - 1.5*width, cm_df["TP@0.5"], width, label="TP", color="#2ecc71")
        ax.bar(x - 0.5*width, cm_df["FN@0.5"], width, label="FN", color="#e74c3c")
        ax.bar(x + 0.5*width, cm_df["FP@0.5"], width, label="FP", color="#e67e22")
        ax.bar(x + 1.5*width, cm_df["TN@0.5"], width, label="TN", color="#3498db")
        ax.set_xticks(x)
        ax.set_xticklabels(cm_df["model"], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Số mẫu")
        ax.set_title("So sánh TP/FN/FP/TN giữa các mô hình (ngưỡng 0.5)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ----- So sánh ở ngưỡng Recall -----
        st.markdown("**So sánh TP / FN / FP / TN giữa các mô hình (ngưỡng ưu tiên Recall):**")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(x - 1.5*width, cm_df["TP@R"], width, label="TP", color="#2ecc71")
        ax.bar(x - 0.5*width, cm_df["FN@R"], width, label="FN", color="#e74c3c")
        ax.bar(x + 0.5*width, cm_df["FP@R"], width, label="FP", color="#e67e22")
        ax.bar(x + 1.5*width, cm_df["TN@R"], width, label="TN", color="#3498db")
        ax.set_xticks(x)
        ax.set_xticklabels(cm_df["model"], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Số mẫu")
        ax.set_title("So sánh TP/FN/FP/TN giữa các mô hình (ngưỡng Recall)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    else:
        st.warning("Chưa có confusion_matrix.csv. Chạy run_experiments.py trước.")

    # ============================================================
    # MỤC 2. ROC VÀ AUC
    # ============================================================
    st.markdown("---")
    st.markdown('<a id="muc-2"></a>', unsafe_allow_html=True)
    st.markdown("## 2. ROC và AUC")

    col_roc, col_thr = st.columns(2, gap="medium")

    with col_roc:
        st.markdown('<a id="muc-2-1"></a>', unsafe_allow_html=True)
        st.markdown("### 2.1. Đường cong ROC")
        roc_path = OUTPUTS / "fig_roc.png"
        if roc_path.exists():
            with st.container(height=520):
                st.image(str(roc_path),
                         caption="Đường cong ROC của các mô hình trên tập test",
                         use_column_width=True)
        else:
            st.warning("Chưa có fig_roc.png. Chạy run_experiments.py trước.")

    with col_thr:
        st.markdown('<a id="muc-2-2"></a>', unsafe_allow_html=True)
        st.markdown("### 2.2. Ảnh hưởng của ngưỡng đến TPR và FPR")
        thr_path = OUTPUTS / "fig_threshold.png"
        if thr_path.exists():
            with st.container(height=520):
                st.image(str(thr_path),
                         caption="Ảnh hưởng của ngưỡng đến TPR và FPR",
                         use_column_width=True)
        else:
            st.warning("Chưa có fig_threshold.png.")

    # ============================================================
    # MỤC 3. TẦM QUAN TRỌNG ĐẶC TRƯNG
    # ============================================================
    st.markdown("---")
    st.markdown('<a id="muc-3"></a>', unsafe_allow_html=True)
    st.markdown("## 3. Tầm quan trọng đặc trưng (Permutation Importance)")

    imp_path = OUTPUTS / "importance_permutation.csv"
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path)
        value_col = "mean_drop" if "mean_drop" in imp_df.columns else "naive_bayes"
        imp_sorted = imp_df.sort_values(value_col, ascending=True)

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["#e74c3c" if v < 0 else "#3498db" for v in imp_sorted[value_col]]
        ax.barh(imp_sorted["name_vi"], imp_sorted[value_col], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("AUC giảm khi xáo trộn yếu tố")
        ax.set_title("Tầm quan trọng đặc trưng (Permutation Importance)")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown("**Bảng chi tiết (9 đặc trưng × 3 mô hình):**")
        st.dataframe(imp_df.round(4), hide_index=True, use_container_width=True)
    else:
        st.warning("Chưa có importance_permutation.csv.")

    # ============================================================
    # MỤC 4. YẾU TỐ ẢNH HƯỞNG CHÍNH
    # ============================================================
    st.markdown("---")
    st.markdown('<a id="muc-4"></a>', unsafe_allow_html=True)
    st.markdown("## 4. Yếu tố ảnh hưởng chính")

    st.markdown('<a id="muc-4-1"></a>', unsafe_allow_html=True)
    st.markdown("### 4.1. Naive Bayes — Log-Likelihood Ratio")
    llr_path = OUTPUTS / "nb_llr.csv"
    if llr_path.exists():
        llr_df = pd.read_csv(llr_path)
        llr_df.columns = [c.strip().lower() for c in llr_df.columns]
        if "name_vi" not in llr_df.columns and "feature" in llr_df.columns:
            llr_df["name_vi"] = llr_df["feature"].apply(lambda x: VI_NAME.get(x, x))

        llr_sorted = llr_df.sort_values("llr", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["#e74c3c" if v > 0 else "#3498db" for v in llr_sorted["llr"]]
        labels = llr_sorted.get("name_vi", llr_sorted["feature"])
        ax.barh(labels, llr_sorted["llr"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Log-Likelihood Ratio (LLR)")
        ax.set_title("Naive Bayes: LLR theo từng yếu tố")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.dataframe(llr_df.round(4), hide_index=True, use_container_width=True)
    else:
        st.warning("Chưa có nb_llr.csv.")

    st.markdown('<a id="muc-4-2"></a>', unsafe_allow_html=True)
    st.markdown("### 4.2. Hệ số Hồi quy logistic")
    logreg_path = OUTPUTS / "logreg_coefficients.csv"
    coef_col = None
    feat_col = None
    logreg_df = None

    if logreg_path.exists():
        logreg_df = pd.read_csv(logreg_path)
        coef_cols = [c for c in logreg_df.columns if "coef" in c.lower()]
        if coef_cols:
            coef_col = coef_cols[0]
            feat_col = [c for c in logreg_df.columns if c != coef_col][0]

            col_l, col_r = st.columns(2)

            with col_l:
                sub = logreg_df.sort_values(coef_col, ascending=True)
                fig, ax = plt.subplots(figsize=(7, 5))
                colors = ["#e74c3c" if v > 0 else "#3498db" for v in sub[coef_col]]
                ax.barh(sub[feat_col], sub[coef_col], color=colors)
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("Hệ số (log-odds)")
                ax.set_title("Hệ số (thanh ngang)", fontsize=10)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            with col_r:
                sub2 = logreg_df.sort_values(coef_col, ascending=False)
                fig, ax = plt.subplots(figsize=(7, 5))
                colors2 = ["#e74c3c" if v > 0 else "#3498db" for v in sub2[coef_col]]
                ax.bar(sub2[feat_col], sub2[coef_col], color=colors2)
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set_ylabel("Hệ số (log-odds)")
                ax.set_title("Hệ số (cột)", fontsize=10)
                ax.tick_params(axis="x", rotation=30, labelsize=8)
                ax.grid(True, alpha=0.3, axis="y")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            st.dataframe(logreg_df.round(4), hide_index=True, use_container_width=True)
    else:
        st.warning("Chưa có logreg_coefficients.csv.")

    st.markdown('<a id="muc-4-3"></a>', unsafe_allow_html=True)
    st.markdown("### 4.3. Tỉ lệ ung thư theo từng mức của yếu tố")
    risk_path = OUTPUTS / "risk_table.csv"
    if risk_path.exists():
        risk_df = pd.read_csv(risk_path)
        st.dataframe(risk_df.round(4), hide_index=True, use_container_width=True)

        if {"feature", "level", "rate"}.issubset(risk_df.columns):
            for feat in risk_df["feature"].unique():
                sub = risk_df[risk_df["feature"] == feat].sort_values("rate", ascending=False)
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.bar(sub["level"], sub["rate"], color="#e67e22")
                ax.set_title(f"Tỉ lệ ung thư theo {VI_NAME.get(feat, feat)}", fontsize=10)
                ax.set_ylabel("Tỉ lệ có ung thư")
                ax.set_ylim(0, 1)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
    else:
        st.warning("Chưa có risk_table.csv.")

    # ============================================================
    # MỤC 5. THÍ NGHIỆM ĐỐI CHỨNG
    # ============================================================
    st.markdown("---")
    st.markdown('<a id="muc-5"></a>', unsafe_allow_html=True)
    st.markdown("## 5. Thí nghiệm đối chứng")

    st.markdown('<a id="muc-5-1"></a>', unsafe_allow_html=True)
    st.markdown("### 5.1. Ảnh hưởng của số bin rời rạc hoá")
    bins_path = OUTPUTS / "exp_bins.csv"
    if bins_path.exists():
        bins_df = pd.read_csv(bins_path)
        fig, ax = plt.subplots(figsize=(9, 4))
        x_col = "n_bins" if "n_bins" in bins_df.columns else bins_df.columns[0]
        y_col = "AUC_test" if "AUC_test" in bins_df.columns else bins_df.columns[-1]
        ax.plot(bins_df[x_col], bins_df[y_col], marker="o", color="#3498db", linewidth=2)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title("Ảnh hưởng của số bin rời rạc hoá đến AUC")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.dataframe(bins_df.round(4), hide_index=True, use_container_width=True)
    else:
        st.warning("Chưa có exp_bins.csv.")

    st.markdown('<a id="muc-5-2"></a>', unsafe_allow_html=True)
    st.markdown("### 5.2. Ảnh hưởng của Laplace smoothing khi dữ liệu ít")
    lap_path = OUTPUTS / "exp_laplace.csv"
    if lap_path.exists():
        lap_df = pd.read_csv(lap_path)
        fig, ax = plt.subplots(figsize=(9, 4))
        if {"n_train", "alpha", "AUC"}.issubset(lap_df.columns):
            for alpha_val in sorted(lap_df["alpha"].unique()):
                sub = lap_df[lap_df["alpha"] == alpha_val]
                ax.plot(sub["n_train"], sub["AUC"], marker="o", label=f"alpha={alpha_val}")
            ax.set_xscale("log")
            ax.set_xlabel("Số mẫu huấn luyện (log scale)")
            ax.set_ylabel("AUC")
            ax.set_title("Ảnh hưởng của Laplace smoothing khi dữ liệu ít")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        st.dataframe(lap_df.round(4), hide_index=True, use_container_width=True)
    else:
        st.warning("Chưa có exp_laplace.csv.")

    # ============================================================
    # MỤC 6. MLP: KIẾN TRÚC VÀ HỘI TỤ
    # ============================================================
    st.markdown("---")
    st.markdown('<a id="muc-6"></a>', unsafe_allow_html=True)
    st.markdown("## 6. MLP: Kiến trúc và hội tụ")

    st.markdown('<a id="muc-6-1"></a>', unsafe_allow_html=True)
    st.markdown("### 6.1. So sánh kiến trúc MLP")
    mlp_path = OUTPUTS / "exp_mlp_arch.csv"
    mlp_df = None

    if mlp_path.exists():
        mlp_df = pd.read_csv(mlp_path)
        st.dataframe(mlp_df.round(4), hide_index=True, use_container_width=True)

        if {"hidden", "AUC_test", "params"}.issubset(mlp_df.columns):
            col_a, col_b = st.columns(2)

            with col_a:
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.bar(mlp_df["hidden"].astype(str), mlp_df["AUC_test"], color="#9b59b6")
                ax.set_xlabel("Kiến trúc hidden layers")
                ax.set_ylabel("AUC test")
                ax.set_title("So sánh kiến trúc MLP theo AUC", fontsize=10)
                ax.tick_params(axis="x", rotation=15, labelsize=8)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            with col_b:
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.bar(mlp_df["hidden"].astype(str), mlp_df["params"], color="#e67e22")
                ax.set_xlabel("Kiến trúc hidden layers")
                ax.set_ylabel("Số tham số")
                ax.set_title("So sánh số tham số của từng kiến trúc MLP", fontsize=10)
                ax.tick_params(axis="x", rotation=15, labelsize=8)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
    else:
        st.warning("Chưa có exp_mlp_arch.csv.")

    st.markdown('<a id="muc-6-2"></a>', unsafe_allow_html=True)
    st.markdown("### 6.2. Đường cong hội tụ huấn luyện MLP")
    curve_path = OUTPUTS / "fig_training_curves.png"
    if curve_path.exists():
        st.image(str(curve_path), caption="Đường cong hội tụ của MLP theo epoch",
                 use_column_width=True)
    else:
        st.warning("Chưa có fig_training_curves.png.")

    st.markdown('<a id="muc-6-3"></a>', unsafe_allow_html=True)
    st.markdown("### 6.3. So sánh AUC validation và test giữa các kiến trúc MLP")
    st.caption("Biểu đồ so sánh trực tiếp AUC trên tập validation và tập test của ba kiến trúc MLP. "
               "Đường nét đứt biểu thị mức trung bình của cả ba kiến trúc.")

    if mlp_df is not None and {"hidden", "AUC_val", "AUC_test"}.issubset(mlp_df.columns):
        fig, ax = plt.subplots(figsize=(10, 5))

        x = np.arange(len(mlp_df))
        width = 0.35

        ax.bar(x - width/2, mlp_df["AUC_val"], width,
               label="AUC validation", color="#3498db", edgecolor="black")
        ax.bar(x + width/2, mlp_df["AUC_test"], width,
               label="AUC test", color="#e74c3c", edgecolor="black")

        mean_val = mlp_df["AUC_val"].mean()
        mean_test = mlp_df["AUC_test"].mean()
        ax.axhline(mean_val, color="#3498db", linestyle="--", alpha=0.5, linewidth=1.2)
        ax.axhline(mean_test, color="#e74c3c", linestyle="--", alpha=0.5, linewidth=1.2)

        ax.set_xticks(x)
        ax.set_xticklabels(mlp_df["hidden"].astype(str), fontsize=9)
        ax.set_xlabel("Kiến trúc hidden layers")
        ax.set_ylabel("AUC")
        ax.set_title("So sánh AUC validation và test giữa các kiến trúc MLP")
        ax.set_ylim(0.70, 0.80)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.warning("Chưa có đủ cột AUC_val và AUC_test trong exp_mlp_arch.csv.")

    # ============================================================
    # MỤC 7. BIỂU ĐỒ EDA
    # ============================================================
    st.markdown("---")
    st.markdown('<a id="muc-7"></a>', unsafe_allow_html=True)
    st.markdown("## 7. Biểu đồ phân tích khám phá dữ liệu")

    st.markdown('<a id="muc-7-1"></a>', unsafe_allow_html=True)
    st.markdown("### 7.1. Tổng quan bốn biểu đồ phân tích")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="white")
    fig.subplots_adjust(hspace=0.4, wspace=0.3)

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor("white")
            for spine in ax.spines.values():
                spine.set_color("black")

    ax = axes[0, 0]
    counts = df["lung_cancer"].value_counts()
    labels, values = [], []
    for label, value in counts.items():
        labels.append({"Yes": "Có ung thư", "No": "Không ung thư"}.get(label, str(label)))
        values.append(value)
    ax.pie(values, labels=labels, autopct="%1.1f%%",
           colors=["#e74c3c", "#3498db"], startangle=90,
           textprops={"color": "black"})
    ax.set_title("(a) Tỉ lệ ung thư phổi trong dữ liệu", fontsize=11)

    ax = axes[0, 1]
    sns.boxplot(data=df, x="lung_cancer", y="age", hue="lung_cancer",
                palette={"No": "#3498db", "Yes": "#e74c3c"}, legend=False, ax=ax)
    ax.set_title("(b) Phân bố tuổi theo tình trạng ung thư", fontsize=11)
    ax.set_xlabel("Ung thư phổi"); ax.set_ylabel("Tuổi")

    ax = axes[1, 0]
    sns.histplot(data=df, x="pack_years", hue="lung_cancer", bins=40,
                 palette={"No": "#3498db", "Yes": "#e74c3c"}, ax=ax, alpha=0.6)
    ax.set_title("(c) Phân bố số gói-năm hút thuốc theo nhãn", fontsize=11)
    ax.set_xlabel("Số gói-năm"); ax.set_ylabel("Số lượng")

    ax = axes[1, 1]
    num_cols = ["age", "pack_years", "lung_cancer_num"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, ax=ax,
                xticklabels=["Tuổi", "Pack-years", "Ung thư"],
                yticklabels=["Tuổi", "Pack-years", "Ung thư"],
                annot_kws={"color": "black"})
    ax.set_title("(d) Ma trận tương quan (biến số)", fontsize=11)
    ax.tick_params(colors="black")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown('<a id="muc-7-2"></a>', unsafe_allow_html=True)
    st.markdown("### 7.2. Tỉ lệ ung thư theo một số yếu tố phân loại")

    cat_feats = ["gender", "radon_exposure", "asbestos_exposure",
                 "copd_diagnosis", "family_history", "alcohol_consumption"]

    LABEL_MAP = {
        "None": "Low",
        "Moderate": "Medium",
        "Heavy": "High",
    }

    VALUE_COLORS = {
        "Yes": "#ff2d2d",
        "No": "#2ecc71",
        "Low": "#f1c40f",
        "Medium": "#2ecc71",
        "High": "#ff2d2d",
        "Male": "#3498db",
        "Female": "#e91e63",
    }

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), facecolor="white")
    fig.subplots_adjust(hspace=0.5, wspace=0.35)
    axes = axes.flatten()

    for i, feat in enumerate(cat_feats):
        ax = axes[i]
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_color("black")

        rate = df.groupby(feat)["lung_cancer_num"].mean()
        rate.index = [LABEL_MAP.get(v, v) for v in rate.index]

        order = ["Low", "Medium", "High"]
        if set(rate.index).issubset(set(order)):
            rate = rate.reindex(order)
        else:
            rate = rate.sort_values(ascending=False)

        colors = [VALUE_COLORS.get(v, "#95a5a6") for v in rate.index]

        rate.plot(kind="bar", ax=ax, color=colors, edgecolor="black")
        ax.set_title(VI_NAME.get(feat, feat), fontsize=11)
        ax.set_ylabel("Tỉ lệ có ung thư")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=0)

    for j in range(len(cat_feats), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ============================================================
    # MỤC 8. ĐÁNH GIÁ MÔ HÌNH NAIVE BAYES
    # ============================================================
    st.markdown("---")
    st.markdown('<a id="muc-8"></a>', unsafe_allow_html=True)
    st.markdown("## 8. Đánh giá mô hình Naive Bayes (thuật toán chính)")

    st.markdown("""
**Naive Bayes rời rạc hoá với hiệu chỉnh Laplace** được chọn làm thuật toán chính cho bài toán
phân loại nguy cơ ung thư phổi với **9 đặc trưng**: 2 biến số (`age`, `pack_years`) và
7 biến phân loại (`gender`, `radon_exposure`, `asbestos_exposure`,
`secondhand_smoke_exposure`, `copd_diagnosis`, `alcohol_consumption`, `family_history`).

### Ưu điểm

- **AUC cao nhất trong các mô hình so sánh**: đạt **0.7699** trên tập test, cao hơn
  Hồi quy logistic (0.7357) và MLP (0.7645). Điều này cho thấy mô hình phân biệt
  hai lớp nguy cơ tốt hơn các baseline.
- **Recall rất cao**: tại ngưỡng 0.5, Recall đạt **91.81%** – đặc biệt quan trọng
  trong bài toán y tế vì giảm thiểu bỏ sót bệnh nhân có nguy cơ cao.
- **Phù hợp với dữ liệu rời rạc hoá**: cấu hình `n_bins=5` cho AUC 0.7699, cao hơn
  đáng kể so với GaussianNB (0.7456). Điều này khẳng định giả định phân phối rời rạc
  phù hợp hơn với đặc trưng hỗn hợp.
- **Chi phí tính toán thấp**: huấn luyện nhanh, không cần GPU, dễ triển khai thực tế
  trên hệ thống nhỏ hoặc môi trường hạn chế tài nguyên.
- **Có khả năng giải thích**: thông qua log-likelihood ratio (LLR), có thể định lượng
  mức độ đóng góp của từng đặc trưng vào quyết định phân loại – lợi thế so với MLP.

### Hạn chế

- **Giả định độc lập giữa các đặc trưng bị vi phạm**: trong thực tế, `pack_years` và
  `copd_diagnosis` có tương quan mạnh; tương tự giữa `radon_exposure` và
  `asbestos_exposure`. Điều này có thể làm giảm độ chính xác xác suất dự đoán.
- **AUC chỉ ở mức khá (~0.77)**: khả năng phân biệt chưa đủ mạnh để sử dụng độc lập
  trong chẩn đoán y khoa; chỉ nên dùng như công cụ hỗ trợ sàng lọc.
- **Dữ liệu mất cân bằng nhẹ (68.7% có bệnh)**: Accuracy dễ gây hiểu nhầm là cao,
  trong khi thực tế cần ưu tiên Precision/Recall/AUC.
- **Nhạy cảm với cách rời rạc hoá**: `n_bins=2` chỉ đạt AUC 0.7178, thấp hơn đáng kể
  so với `n_bins=5`. Việc chọn số bin cần được kiểm chứng qua cross-validation.
- **Không nắm bắt được tương tác phi tuyến phức tạp**: do giả định độc lập, mô hình
  bỏ qua các tương tác giữa đặc trưng (ví dụ: tuổi × số năm hút thuốc).

### Kết luận

Naive Bayes rời rạc hoá (Laplace, `n_bins=5`) là lựa chọn **hợp lý và cân bằng** cho
bài toán này nhờ:

- AUC cao nhất trong các mô hình đã thử nghiệm.
- Recall cao (91.81%) – phù hợp mục tiêu y tế.
- Khả năng giải thích qua LLR.
- Chi phí tính toán thấp, dễ triển khai.

Tuy nhiên, cần lưu ý các hạn chế về giả định độc lập và AUC chưa đủ mạnh để dùng độc lập.
Trong triển khai thực tế, nên kết hợp với các mô hình mạnh hơn (như MLP) hoặc dùng
Naive Bayes như một mô hình baseline có thể giải thích trong hệ thống hỗ trợ sàng lọc.
""")