# Phân loại nguy cơ ung thư phổi và xác định các yếu tố ảnh hưởng chính

Hệ thống học máy **tự cài đặt** các thuật toán (Naive Bayes, Hồi quy logistic, MLP bằng PyTorch, các chỉ số đánh giá,
permutation importance). `scikit-learn` chỉ dùng làm **mô hình đối chứng**, không phải sản phẩm chính.

- Dữ liệu: `data/lung_cancer_dataset.csv` (Kaggle, `mikeytracegod/lung-cancer-risk-dataset`), 50.000 hồ sơ, 9 đặc trưng.
- Bài toán: phân loại nhị phân (có / không ung thư phổi) + tìm yếu tố mà mô hình dựa vào nhiều nhất.
- Chạy được trên laptop, không cần GPU. Toàn bộ quy trình mất khoảng **1 phút**.

## 1. Chạy như thế nào

```bash
pip install -r requirements.txt
python bai2_naive_bayes.py                                   # tái hiện Bài 2 (đề trong ảnh) từng bước
python run_experiments.py --data data/lung_cancer_dataset.csv  # huấn luyện + đánh giá + phân tích -> outputs/
python predict.py --demo                                     # dự đoán thử 2 hồ sơ mẫu
streamlit run app.py                                         # giao diện nhập hồ sơ
```

Tuỳ chọn của `run_experiments.py`: `--target_recall 0.95` (đổi mục tiêu Recall), `--quick` (bỏ thí nghiệm phụ),
`--skip_baselines` (không dùng scikit-learn). Thư mục `outputs/` đã có sẵn kết quả lần chạy của tôi
(trừ `outputs/models/` vì phải tạo lại trên máy bạn: chạy `run_experiments.py` là có).

## 2. Cấu trúc

```
bai2_naive_bayes.py     Bài 2: tính tay từng bước (phân số) rồi đối chiếu với lớp NaiveBayes của hệ thống
run_experiments.py      Chạy toàn bộ quy trình, sinh bảng + biểu đồ + lưu mô hình
predict.py / app.py     Dự đoán cho hồ sơ mới (dòng lệnh / giao diện Streamlit)
riskml/
  preprocess.py         Đọc dữ liệu, chia train/val/test phân tầng, chuẩn hoá, one-hot, chia khoảng
  naive_bayes.py        Naive Bayes + làm trơn Laplace (+ biến thể Gaussian)
  logreg.py             Hồi quy logistic, mini-batch gradient descent (NumPy)
  mlp.py                MLP PyTorch, tự viết vòng lặp huấn luyện, Adam, Dropout, dừng sớm
  metrics.py            Confusion matrix, Precision/Recall/F1, ROC-AUC, chọn ngưỡng theo Recall
  importance.py         Permutation importance, bảng log-likelihood ratio, bảng tỉ lệ bệnh theo yếu tố
  bundle.py, inference.py   Đóng gói mô hình, dự đoán + giải thích một hồ sơ
outputs/                Kết quả: summary.md, metrics_test.csv, fig_*.png, các bảng thí nghiệm
```

## 3. Kiến thức AI được dùng (để đưa vào báo cáo)

| Nội dung | Thể hiện ở đâu |
|---|---|
| Học có giám sát, chia train/val/test phân tầng, chống rò rỉ dữ liệu (tiền xử lý chỉ học từ train) | `preprocess.py` |
| **Naive Bayes**: P(c\|x) ∝ P(c)·ΠP(xⱼ\|c), giả định độc lập có điều kiện, tính trong không gian log | `naive_bayes.py`, `bai2_naive_bayes.py` |
| **Làm trơn Laplace** giải quyết tần suất bằng 0 | `naive_bayes.py`, thí nghiệm (a) |
| Hồi quy logistic, hàm sigmoid, cross-entropy, gradient descent | `logreg.py` |
| Mạng nơ-ron, lan truyền ngược, Adam, Dropout, weight decay, early stopping | `mlp.py` |
| Chỉ số: Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, log-loss; chọn ngưỡng theo Recall | `metrics.py` |
| Giải thích mô hình: permutation importance, log-likelihood ratio | `importance.py` |
| Thí nghiệm đối chứng: Laplace, cách xử lý biến số, kiến trúc MLP, so với sklearn | `run_experiments.py` |

## 4. Kết quả trên tập test (7.500 hồ sơ, ngưỡng 0.5)

| Mô hình | AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Naive Bayes (chia 5 khoảng, Laplace) | **0.770** | 0.737 | 0.753 | 0.918 | 0.828 |
| Naive Bayes (Gaussian cho biến số) | 0.746 | 0.725 | 0.740 | 0.925 | 0.822 |
| Hồi quy logistic (tự cài đặt) | 0.736 | 0.717 | 0.744 | 0.898 | 0.813 |
| MLP (PyTorch) | 0.765 | 0.734 | 0.753 | 0.912 | 0.825 |
| [Đối chứng] Random Forest | 0.765 | 0.737 | 0.759 | 0.905 | 0.825 |
| [Đối chứng] Logistic Regression sklearn | 0.736 | 0.717 | 0.743 | 0.899 | 0.814 |
| [Đối chứng] Luôn đoán "có ung thư" | 0.500 | 0.687 | 0.687 | 1.000 | 0.815 |

Hồi quy logistic tự cài đặt cho kết quả trùng với bản sklearn (0.736 và 0.736), chứng tỏ cài đặt đúng.

**Các phát hiện chính (trung thực, kể cả điểm yếu):**

1. **Quan hệ với bệnh không tuyến tính.** Naive Bayes chia khoảng, MLP và Random Forest (AUC ≈ 0.765–0.770) đều
   hơn hồi quy logistic tuyến tính (0.736). Ví dụ số gói-năm hút thuốc: ≤ 19.8 thì tỉ lệ bệnh khoảng 41%, còn từ 19.8
   trở lên khoảng 75% và gần như phẳng. Tuổi tăng theo bậc quanh mốc 50.
2. **Các mô hình chạm "trần" khoảng 0.77.** MLP không vượt được Naive Bayes; MLP to hơn không giúp thêm (0.7625–0.7647).
   Nghĩa là 9 đặc trưng chỉ chứa lượng thông tin có hạn.
3. **Yếu tố ảnh hưởng nhất** (AUC giảm khi xáo trộn): số gói-năm hút thuốc (≈ 0.097), tiếp xúc amiăng (0.042),
   COPD (0.033), radon (0.029), tuổi (0.026), tiền sử gia đình (0.017), khói thuốc thụ động (0.011); uống rượu gần
   như không đáng kể (0.002) và **giới tính không có ảnh hưởng** (0.000). Ba mô hình khác nhau cho thứ hạng gần giống nhau.
4. **Accuracy dễ gây hiểu nhầm.** Luôn đoán "có ung thư" đã đạt 68.7%; mô hình tốt nhất chỉ hơn khoảng 5 điểm phần trăm.
   Khi chọn ngưỡng để Recall ≥ 90% thì Specificity chỉ khoảng 32–38%, tức nhiều cảnh báo nhầm. Đây là đánh đổi
   phải nêu trong báo cáo.
5. **Laplace có tác dụng khi dữ liệu ít:** với 20 mẫu huấn luyện, α = 0 làm 6.5% mẫu test "bế tắc" (mọi lớp đều
   bằng 0) và AUC chỉ 0.545, còn α = 1 cho 0.630. Từ khoảng 500 mẫu trở lên không còn khác biệt. Đây chính là hiện
   tượng ở Bài 2.

## 5. Lưu ý và hạn chế (nên ghi vào báo cáo)

- **Dữ liệu có dấu hiệu là dữ liệu mô phỏng:** các biến phân bố gần đều tuyệt đối (radon 1/3-1/3-1/3, các biến Có/Không 50-50),
  tỉ lệ ung thư 68.7% (trang mô tả nói khoảng 25%, và cả hai đều cao hơn nhiều so với thực tế). Vì vậy "yếu tố ảnh
  hưởng" chỉ là **yếu tố mô hình dựa vào trên bộ dữ liệu này**, không chứng minh quan hệ nhân quả ngoài đời thực.
- Cột `alcohol_consumption` có giá trị chữ `None` (không uống rượu). Pandas mặc định coi đó là thiếu dữ liệu; code đã
  xử lý bằng `keep_default_na=False`.
- Xác suất mô hình đưa ra phản ánh phân bố của bộ dữ liệu (nền 68.7%), **không phải xác suất mắc bệnh thực tế**.
- Mới đánh giá bằng một lần chia dữ liệu (seed cố định). Có thể mở rộng: k-fold cross-validation, hiệu chỉnh xác suất
  (calibration), SHAP.
- Đây là công cụ học tập, **không thay thế chẩn đoán y khoa**.

## 6. Gợi ý nội dung theo mẫu slide

**Nội dung tìm hiểu:** Naive Bayes (nền tảng xác suất, giả định độc lập, làm trơn Laplace, ví dụ Bài 2) và
đánh giá mức độ quan trọng của đặc trưng bằng permutation importance.

**Chủ đề bài tập lớn: trả lời 3 câu hỏi của mẫu**
1. *Nhiệm vụ cụ thể:* phân loại hồ sơ có / không ung thư phổi và xếp hạng yếu tố ảnh hưởng.
2. *Hướng giải quyết:* dataset 50.000 hồ sơ, 9 đặc trưng → tiền xử lý và chia 70/15/15 → 3 mô hình tự cài đặt
   (Naive Bayes, Hồi quy logistic, MLP) + đối chứng (Random Forest, sklearn) → chọn ngưỡng theo Recall → phân tích
   yếu tố → ứng dụng nhập hồ sơ.
3. *Chỉ số đánh giá:* ROC-AUC, Recall, Precision, F1, Specificity, ma trận nhầm lẫn; so với mốc "luôn đoán có bệnh".
