# Kết quả thực nghiệm

## 1. Dữ liệu

- Số hồ sơ: **50,000**, số đặc trưng: **9** (2 số, 7 phân loại)
- Tỉ lệ có ung thư phổi: **68.7%** (lệch lớp nhẹ -> Accuracy đơn thuần dễ gây hiểu nhầm)
- Dòng trùng: 0, ô thiếu: 0 (giá trị 'None' của cột uống rượu là mức 'không uống', không phải dữ liệu thiếu)

- Chia phân tầng 70/15/15: train 35,000 | validation 7,500 | test 7,500


## 2. Kết quả trên tập test

| model | AUC | Acc@0.5 | Prec@0.5 | Rec@0.5 | F1@0.5 |
|---|---|---|---|---|---|
| Naive Bayes (rời rạc hoá, Laplace) | 0.7699 | 0.7371 | 0.7533 | 0.9181 | 0.8276 |
| Naive Bayes (Gaussian cho biến số) | 0.7456 | 0.7248 | 0.7396 | 0.9253 | 0.8221 |
| Hồi quy logistic (tự cài đặt) | 0.7357 | 0.7171 | 0.7437 | 0.8976 | 0.8134 |
| Mạng nơ-ron MLP (PyTorch) | 0.7645 | 0.7340 | 0.7535 | 0.9109 | 0.8248 |
| [Đối chứng] Random Forest (sklearn) | 0.7654 | 0.7365 | 0.7585 | 0.9047 | 0.8252 |
| [Đối chứng] Logistic Regression (sklearn) | 0.7356 | 0.7171 | 0.7433 | 0.8985 | 0.8136 |
| [Đối chứng] Luôn đoán 'có ung thư' | 0.5000 | 0.6872 | 0.6872 | 1.0000 | 0.8146 |

Ngưỡng được chọn trên tập **validation** sao cho Recall ≥ 90%, rồi áp dụng cho test:

| model | thr(R≥90%) | Acc@R | Prec@R | Rec@R | Spec@R | F1@R |
|---|---|---|---|---|---|---|
| Naive Bayes (rời rạc hoá, Laplace) | 0.5279 | 0.7376 | 0.7616 | 0.8999 | 0.3811 | 0.8250 |
| Naive Bayes (Gaussian cho biến số) | 0.5284 | 0.7216 | 0.7468 | 0.9001 | 0.3295 | 0.8163 |
| Hồi quy logistic (tự cài đặt) | 0.5017 | 0.7171 | 0.7442 | 0.8964 | 0.3231 | 0.8132 |
| Mạng nơ-ron MLP (PyTorch) | 0.5111 | 0.7332 | 0.7575 | 0.8999 | 0.3670 | 0.8226 |
| [Đối chứng] Random Forest (sklearn) | 0.5026 | 0.7361 | 0.7591 | 0.9024 | 0.3708 | 0.8246 |
| [Đối chứng] Logistic Regression (sklearn) | 0.5032 | 0.7169 | 0.7441 | 0.8964 | 0.3227 | 0.8132 |
| [Đối chứng] Luôn đoán 'có ung thư' | 0.5000 | 0.6872 | 0.6872 | 1.0000 | 0.0000 | 0.8146 |

Mô hình tốt nhất theo AUC trên validation: **Naive Bayes (rời rạc hoá, Laplace)**.


## 3. Thí nghiệm đối chứng

### (a) Làm trơn Laplace khi dữ liệu huấn luyện ít (Naive Bayes)

'Bế tắc' = mẫu test mà mọi lớp đều có xác suất 0 (chỉ xảy ra khi α = 0).

| n_train | alpha | AUC | Accuracy | %mẫu_test_bế_tắc(P=0) |
|---|---|---|---|---|
| 20 | 0.000 | 0.545 | 0.650 | 6.479 |
| 20 | 1.000 | 0.630 | 0.659 | 0.000 |
| 50 | 0.000 | 0.643 | 0.678 | 0.000 |
| 50 | 1.000 | 0.672 | 0.690 | 0.000 |
| 100 | 0.000 | 0.697 | 0.704 | 0.000 |
| 100 | 1.000 | 0.698 | 0.700 | 0.000 |
| 500 | 0.000 | 0.750 | 0.732 | 0.000 |
| 500 | 1.000 | 0.750 | 0.731 | 0.000 |
| 5000 | 0.000 | 0.766 | 0.737 | 0.000 |
| 5000 | 1.000 | 0.767 | 0.737 | 0.000 |
| 35000 | 0.000 | 0.770 | 0.737 | 0.000 |
| 35000 | 1.000 | 0.770 | 0.737 | 0.000 |

### (b) Cách xử lý biến số liên tục trong Naive Bayes (số khoảng chia so với Gaussian)

| n_bins | AUC_val | AUC_test |
|---|---|---|
| 2 | 0.7211 | 0.7178 |
| 3 | 0.7467 | 0.7387 |
| 5 | 0.7693 | 0.7699 |
| 8 | 0.7606 | 0.7602 |
| 10 | 0.7695 | 0.7696 |
| 20 | 0.7687 | 0.7699 |
| Gaussian | 0.7472 | 0.7456 |

### (c) Kiến trúc MLP

| hidden | dropout | params | best_epoch | AUC_val | AUC_test |
|---|---|---|---|---|---|
| (16,) | 0.0000 | 209 | 72 | 0.7631 | 0.7625 |
| (64, 32) | 0.2000 | 2881 | 54 | 0.7629 | 0.7645 |
| (128, 64, 32) | 0.3000 | 11905 | 34 | 0.7641 | 0.7645 |

## 4. Yếu tố ảnh hưởng (permutation importance, AUC giảm khi xáo trộn yếu tố)

| Yếu tố | Naive Bayes | Logistic Reg. | MLP | Trung bình |
|---|---|---|---|---|
| Số gói-năm hút thuốc | 0.1116 | 0.0691 | 0.1111 | 0.0973 |
| Tiếp xúc amiăng | 0.0414 | 0.0439 | 0.0402 | 0.0419 |
| Bệnh phổi tắc nghẽn (COPD) | 0.0329 | 0.0351 | 0.0318 | 0.0333 |
| Phơi nhiễm radon | 0.0301 | 0.0297 | 0.0278 | 0.0292 |
| Tuổi | 0.0283 | 0.0244 | 0.0256 | 0.0261 |
| Tiền sử gia đình | 0.0156 | 0.0181 | 0.0163 | 0.0167 |
| Khói thuốc thụ động | 0.0103 | 0.0114 | 0.0097 | 0.0105 |
| Uống rượu | 0.0025 | 0.0025 | 0.0020 | 0.0023 |
| Giới tính | -0.0002 | -0.0001 | 0.0002 | -0.0000 |
