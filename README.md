# Phát hiện nguyên liệu nấu ăn: FCOS (E0–E9) & YOLO11n (E10–E11)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cas233/AI-CN/blob/main/Code/Bai_tap.ipynb)

Kho mã nguồn thực hành và báo cáo thực nghiệm học phần **Học sâu** (UNETI) trên bộ dữ liệu sạch **`Ingredients_clean`** (`3.640` ảnh, `20` lớp nguyên liệu: `2.543 train / 547 valid / 550 test`).

Toàn bộ dữ liệu và 12 bộ trọng số đã huấn luyện đủ 50 epoch (`E0–E11`) được lưu trên **GitHub Releases (`v1.0`)**. Notebook [Code/Bai_tap.ipynb](Code/Bai_tap.ipynb) tự động tải về và giải nén ngay ở Mục `0.1` — **không cần gắn kết Google Drive cá nhân** và **không cần huấn luyện lại**.

---

## 1. Hướng dẫn chạy thử

### Cách A — Chạy trực tiếp trên Google Colab (Khuyên dùng)
1. Bấm nút **Open in Colab** ở đầu trang (hoặc mở trực tiếp: https://colab.research.google.com/github/Cas233/AI-CN/blob/main/Code/Bai_tap.ipynb).
2. *(Tùy chọn)* Chọn **Runtime → Change runtime type → T4 GPU** để tốc độ suy luận và vẽ hình nhanh nhất.
3. Bấm **Runtime → Run all**. Ở Mục `0.1`, notebook sẽ tự động:
   - Cài đặt đúng phiên bản `ultralytics==8.3.200`, `torchmetrics`, `pycocotools`.
   - Tải và giải nén `Ingredients_clean.zip` (~115 MB) và `Ket_qua_gon_weights.zip` (~478 MB) từ GitHub Releases `v1.0`.
   - Nạp thẳng checkpoint `best.pt` và `history.csv` của cả 12 thí nghiệm `E0–E11` để tái hiện toàn bộ bảng biểu, hình trực quan và demo.

### Cách B — Chạy trên máy cá nhân (Local)
```bash
git clone https://github.com/Cas233/AI-CN.git
cd AI-CN
pip install -r requirements.txt
jupyter notebook Code/Bai_tap.ipynb
```
Khi chạy cell Mục `0.1`, notebook sẽ tự động tải dữ liệu về `Datasets/Ingredients_clean/` và trọng số về `Ket_qua_gon/official/` (bỏ qua nếu bạn đã tải sẵn).

---

## 2. Tài nguyên dữ liệu & trọng số (GitHub Releases `v1.0`)

Trang Release: https://github.com/Cas233/AI-CN/releases/tag/v1.0

| Tệp đính kèm | Dung lượng | Nội dung |
| --- | :---: | --- |
| [`Ingredients_clean.zip`](https://github.com/Cas233/AI-CN/releases/download/v1.0/Ingredients_clean.zip) | ~115 MB | Bộ dữ liệu sạch (`3.640` ảnh, `20` lớp, định dạng YOLOv11) |
| [`Ket_qua_gon_weights.zip`](https://github.com/Cas233/AI-CN/releases/download/v1.0/Ket_qua_gon_weights.zip) | ~478 MB | Trọng số `best.pt`, `history.csv`, `best_per_class.json`, `summary.csv` và hình kết quả của `E0–E11` (đã lược bỏ `last.pt`) |

---

## 3. Tóm tắt chuỗi thực nghiệm `E0–E11` (50 epoch, `SEED = 42`, `imgsz = 640`)

| Mã | Dòng mô hình | Cấu hình chính | Val mAP@0.5:0.95 |
| :---: | --- | --- | :---: |
| `E0` | FCOS (ResNet18) | Baseline `C5` đơn mức, IoU loss | `0.7751` |
| `E1` | FCOS (ResNet18) | + FPN `P3–P5` đa mức | `0.8071` |
| `E2` | FCOS (ResNet18) | + Center Sampling (`1.5 × stride`) | `0.8238` |
| `E3` | FCOS (ResNet18) | + Centerness | `0.8227` |
| `E4` | FCOS (ResNet18) | + Tách nhánh `Head` (cls/reg) | `0.8386` |
| `E5` | FCOS (ResNet18) | Thay Box Loss bằng **GIoU** | `0.8396` |
| `E6` | FCOS (ResNet18) | Thay Box Loss bằng **CIoU** | `0.8422` |
| `E7` | FCOS (ResNet18) | + Khối chú ý **CBAM** | `0.8408` |
| `E8` | FCOS (ResNet18) | + Data Augmentation (`Flip` + `Jitter ±15%`) | **`0.8463`** |
| `E9` | FCOS (ResNet18) | + Đóng băng backbone & BatchNorm 10 epoch đầu | `0.8422` |
| `E10` | YOLO11n | Huấn luyện từ đầu (`pretrained=False`) | `0.8509` |
| `E11` | YOLO11n | Transfer Learning (`yolo11n.pt`, `pretrained=True`) | **`0.8973`** |

---

## 4. Cấu trúc kho mã nguồn

```text
AI-CN/
├── Code/
│   ├── Bai_tap.ipynb        # Notebook thực nghiệm chính (FCOS E0–E9 & YOLO11n E10–E11)
│   └── clean_dataset.py     # Script làm sạch dữ liệu trùng/gần trùng sang Ingredients_clean
├── .gitignore
├── requirements.txt
└── README.md
```

> **Lưu ý an toàn tập `test`:** Notebook mặc định đặt `RUN_FINAL_TEST = False` để giữ kín tập `test` trong suốt quá trình EDA, chọn mô hình và tinh chỉnh ngưỡng trên `valid`. Để chạy đánh giá cuối trên `test`, đổi cờ này thành `True` ở Mục `0.3` trước khi chạy Mục `8`.
