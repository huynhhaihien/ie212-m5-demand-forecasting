# Thí nghiệm chạy trên Kaggle (Bước 9B, mô hình 2, Bước 9 trên mô hình 2)

Các notebook đã gói sẵn code (ô `%%writefile`), chỉ cần import vào Kaggle, gắn dữ liệu cuộc thi
`m5-forecasting-accuracy`, bật Internet rồi Save & Run All. Các file `.py` ở đây là bản giống code trong notebook.

| Notebook | Script | Làm gì | Máy | Kết quả |
|---|---|---|---|---|
| `buoc9b_kaggle.ipynb` | `hybrid.py` | LightGBM 17 đặc trưng và LightGBM + LSTM theo ý tưởng bài #43 (dự báo đệ quy) | GPU T4 x2 | `results/9b/hybrid_results.csv`, `buoc9b.log` |
| `buoc9b_chan_doan_kaggle.ipynb` | `diag.py` | Chẩn đoán validation WRMSSE 1,13 của bản lai (cần gắn thêm output notebook trên để lấy `lstm.pt`) | GPU | `results/9b/diag*` |
| `buoc9b_C_baseline43_kaggle.ipynb` | `hybrid43_s28.py` | Baseline #43 đầy đủ trên M5 (Bảng I lùi 28 ngày, Bảng III, LSTM) và mô hình 2 (bỏ LSTM) | GPU T4 x2 | `results/9b/hybrid43s28_results.csv`, `buoc9b_43s28.log`, `*_gain.csv`; model `lightgbm_43s28.txt` (không commit) |
| `buoc9_v2_kaggle.ipynb` | `update_strategies_v2.py` | Bước 9 (giữ nguyên / huấn luyện lại / tăng dần) trên mô hình 2; sửa `SEEDS` để chạy từng seed | CPU | `results/step9_v2/` |

Chi tiết quyết định, số liệu và các điểm khác bài #43: xem `Nhat_ky.md` của nhóm.
