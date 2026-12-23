"""Dự đoán nguy cơ ung thư phổi cho một hồ sơ mới bằng mô hình đã huấn luyện (sau khi chạy run_experiments.py).

Ví dụ:
    python predict.py --demo
    python predict.py --age 62 --gender Male --pack_years 45 --radon High --asbestos Yes \
                      --secondhand Yes --copd Yes --alcohol Heavy --family Yes --model mlp
"""
import argparse

from riskml.bundle import MODEL_NAMES, Bundle
from riskml.inference import DISCLAIMER, predict_patient
from riskml.preprocess import LEVELS, VI_NAME

DEMO = {"age": 62, "gender": "Male", "pack_years": 45.0, "radon_exposure": "High", "asbestos_exposure": "Yes",
        "secondhand_smoke_exposure": "Yes", "copd_diagnosis": "Yes", "alcohol_consumption": "Heavy",
        "family_history": "Yes"}
LOW_DEMO = {"age": 25, "gender": "Female", "pack_years": 0.5, "radon_exposure": "Low", "asbestos_exposure": "No",
            "secondhand_smoke_exposure": "No", "copd_diagnosis": "No", "alcohol_consumption": "None",
            "family_history": "No"}


def show(res, rec):
    print("\nHồ sơ:", {VI_NAME[k]: v for k, v in rec.items()})
    print(f"\nMô hình: {MODEL_NAMES[res['model']]}")
    print(f"Xác suất có ung thư phổi (theo bộ dữ liệu huấn luyện): {res['probability']:.1%}")
    print(f"Ngưỡng quyết định: {res['threshold']:.3f}  |  tỉ lệ chung của bộ dữ liệu: {res['base_rate']:.1%}")
    print("=> KẾT LUẬN:", "NGUY CƠ CAO (cần tham khảo ý kiến bác sĩ)" if res["is_high"] else "Nguy cơ thấp hơn ngưỡng")
    print("\nXác suất theo từng mô hình:")
    for k, v in res["all_probs"].items():
        print(f"   {MODEL_NAMES[k]:<42} {v:6.1%}")
    print("\nYếu tố nào đẩy kết quả lên/xuống? (Naive Bayes: ln tỉ số hợp lý, > 0 nghiêng về 'có bệnh')")
    print(f"   Prior log-odds: {res['nb_prior_logodds']:+.3f}")
    for c, d in sorted(res["nb_explain"].items(), key=lambda kv: -abs(kv[1]["llr"])):
        print(f"   {VI_NAME[c]:<30} = {str(d['value']):<12} {d['llr']:+.3f}")
    print(f"\n{DISCLAIMER}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="outputs/models")
    ap.add_argument("--model", default=None, choices=list(MODEL_NAMES))
    ap.add_argument("--demo", action="store_true", help="chạy thử với 2 hồ sơ mẫu")
    ap.add_argument("--age", type=float); ap.add_argument("--pack_years", type=float)
    ap.add_argument("--gender", choices=LEVELS["gender"])
    ap.add_argument("--radon", choices=LEVELS["radon_exposure"])
    ap.add_argument("--asbestos", choices=LEVELS["asbestos_exposure"])
    ap.add_argument("--secondhand", choices=LEVELS["secondhand_smoke_exposure"])
    ap.add_argument("--copd", choices=LEVELS["copd_diagnosis"])
    ap.add_argument("--alcohol", choices=LEVELS["alcohol_consumption"])
    ap.add_argument("--family", choices=LEVELS["family_history"])
    a = ap.parse_args()

    bundle = Bundle.load(a.models)
    model = a.model or bundle.meta.get("best_model", "naive_bayes")
    if a.demo or a.age is None:
        for rec in (DEMO, LOW_DEMO):
            show(predict_patient(bundle, rec, model), rec)
            print("\n" + "=" * 78)
        return
    rec = {"age": a.age, "gender": a.gender, "pack_years": a.pack_years, "radon_exposure": a.radon,
           "asbestos_exposure": a.asbestos, "secondhand_smoke_exposure": a.secondhand,
           "copd_diagnosis": a.copd, "alcohol_consumption": a.alcohol, "family_history": a.family}
    if any(v is None for v in rec.values()):
        raise SystemExit("Cần nhập đủ mọi trường (xem --help), hoặc dùng --demo.")
    show(predict_patient(bundle, rec, model), rec)


if __name__ == "__main__":
    main()
