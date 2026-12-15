# Báo cáo Đo lường Hiệu năng Hệ thống Big Data (Bước 11)

## 1. Khả năng mở rộng song song của PySpark Batch ETL (59.181.090 bản ghi)
- **Môi trường thử nghiệm:** Docker container cấu hình .env.light, Driver Heap 1500m, nén Snappy Parquet phân vùng theo store_id.

| Cấu hình CPU (local[k]) | Thời gian thực thi (giây) | Thông lượng trung bình (dòng/giây) | Hệ số tăng tốc (Speedup) | Phân tích kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **1 core** (local[1]) | 575,40 | ~102.852 | 1,00x | Mốc cơ sở đơn luồng; bộ nhớ Heap 1,5 GB đáp ứng đủ cho 1 task tuần tự. |
| **2 cores** (local[2]) | 418,51 | ~141.409 | **1,37x** | **Điểm tối ưu cục bộ:** Giảm 27,3% thời gian thực thi nhờ tận dụng song song hóa đa nhân. |
| **4 cores** (local[4]) | 1.173,73 | ~50.421 | 0,49x | **Bão hòa RAM & I/O:** 4 luồng chia sẻ cùng 1.500 MB Driver Heap gây thu gom rác (GC) liên tục và tranh chấp I/O ghi Parquet trên WSL2. |
| **8 cores** (local[8]) | 711,10 | 83.224,71 | — | Nghiệm thu Parquet **PASS** với 59.181.090 dòng, đủ 10 phân vùng store_id và khóa (id, d) duy nhất. |

Lượt **8 cores** dùng cấu hình .env.light và Driver Heap 1500m. Lượt này được đo trên máy khác với các lượt 1, 2 và 4 core nên cột Speedup để trống.

## 2. Thông lượng và Độ trễ của luồng suy luận thời gian thực (Kafka + Spark Streaming)
- **Tập dữ liệu kiểm thử:** Cửa hàng CA_1 (56 ngày = **170.744 bản ghi**, gồm 85.372 bản ghi Warmup và 85.372 bản ghi Test).
- **Quy trình đo:** Khởi động Spark Structured Streaming trước ở trạng thái sẵn sàng lắng nghe, sau đó phát dữ liệu từ Kafka Producer qua 4 partitions (cks=all).

| Chỉ số đo lường | Giá trị thực nghiệm | Ý nghĩa vận hành |
| :--- | :---: | :--- |
| **Tốc độ phát của Kafka Producer** | **2.801,7 – 3.703,4 msg/s** | Đáp ứng dư giả nhịp độ phát sinh dữ liệu bán lẻ thực tế theo ngày. |
| **Thông lượng xử lý Spark Streaming** | **4.846,9 rows/s** *(Max: 6.010,4)* | Cao hơn tốc độ phát của Producer, đảm bảo luồng tiêu thụ không bị ứ đọng dài hạn. |
| **Độ trễ đầu-cuối trung vị (p50)** | **3.607,3 ms** (~3,61 giây) | 50% bản ghi dự báo hoàn tất cập nhật state, tính 17 đặc trưng và suy luận LightGBM trong vòng 3,6 giây. |
| **Độ trễ đầu-cuối phân vị 95 (p95)** | **9.925,5 ms** (~9,93 giây) | 95% bản ghi hoàn tất dưới 10 giây (bao gồm chu kỳ gom vi lô 2 giây). |
