# Dashboard M5 — Bước 13

Ứng dụng Streamlit hiển thị Batch Forecast, dự báo Streaming và benchmark. Trong tab **Streaming**, chọn **Replay** để đọc artifact v1/v2 đã lưu hoặc **Live** để theo dõi output của một lượt Streaming v2.

## Chuẩn bị và chạy

Dùng Python 3.11. Từ `dashboard/`, cài môi trường riêng để giữ nguyên dependency Spark/Kafka:

```powershell
python -m venv ../work/dashboard-venv
$python = '../work/dashboard-venv/Scripts/python.exe'
& $python -m pip install -r requirements.lock.txt
$baseline = Read-Host 'Thu muc Full Baseline'
$actual = Read-Host 'Thu muc Parquet m5_sales_long'
& $python -m streamlit run app.py --server.address 127.0.0.1 -- --baseline "$baseline" --actual "$actual"
```

Trên Linux/macOS dùng `../work/dashboard-venv/bin/python`. Chạy từ `dashboard/` để Streamlit đọc theme của ứng dụng.

| Tham số tùy chọn | Ý nghĩa |
|---|---|
| `--streaming-benchmark` | CSV của một lượt Streaming cụ thể. Khi bỏ qua, ứng dụng đọc benchmark đã công bố trong `streaming/`. |
| `--streaming-forecasts` | Thư mục `batch_<batch_id>.parquet` của **chính lượt CSV tùy chọn**. Cần truyền đồng thời `--streaming-benchmark`. |
| `--streaming-forecast-csv` | File CSV dự báo đã lưu của Streaming v2. Dùng thay cho `--streaming-forecasts`. Nếu bỏ qua `--streaming-benchmark`, dùng benchmark v2 trên repo. |
| `--etl-benchmark` | CSV thời gian Batch ETL dùng ở Kiểm chứng. |
| `--wrmsse-checks` | Kết quả đối chiếu WRMSSE Python/R. |
| `--live-run` | Thư mục host của một lượt v2, chứa `streaming_benchmark_v2.csv`, `forecasts/` và mốc actual tùy chọn. |
| `--live-refresh-seconds` | Khoảng tự cập nhật Live, tối thiểu 1 giây, mặc định 5 giây. |

### Replay Streaming v2 CA_1 từ CSV

```powershell
$streamForecast = Read-Host 'Duong dan streaming_forecasts_v2_ca1.csv'
& $python -m streamlit run app.py --server.address 127.0.0.1 -- --baseline "$baseline" --actual "$actual" --streaming-forecast-csv "$streamForecast"
```

Chọn **Streaming → V2**. Giữ CSV bàn giao ngoài Git, chẳng hạn trong thư mục `work/`. Loader kiểm tra khóa `(store_id, id, target_date)`, độ lệch 28 ngày, số dòng và latency tối đa so với benchmark. Nếu CSV có `batch_id`, loader kiểm tra thêm số dòng và percentile của từng batch. File CA_1 bàn giao không có `batch_id`. Các KPI theo batch vẫn lấy từ benchmark và giao diện không gán batch cho từng dòng dự báo.

### Chỉ số demo chính thức cho CA_1

Chọn **Streaming → Replay → V2**. Dữ liệu bàn giao chỉ gồm CA_1, với 3.049 chuỗi và 28 ngày đích từ 25/04 đến 22/05/2016. Đây là Replay dữ liệu lịch sử. Phần theo sản phẩm hiển thị `y_pred` và `y_true` theo `target_date`. Phần tổng hợp CA_1 giữ nguyên phạm vi cửa hàng khi đổi sản phẩm:

- **Tổng doanh số theo ngày** cộng riêng `y_pred` và `y_true` của tất cả chuỗi CA_1 trong ngày đích.
- **RMSE theo ngày** lấy căn bậc hai của trung bình `(y_pred - y_true)²` trên các chuỗi CA_1 trong ngày đích.
- **Latency toàn lượt dự báo** tính percentile tuyến tính trên 85.372 giá trị `latency_ms` trong CSV dự báo. Kết quả gốc là p50 1.432,5245 ms và p95 2.611,6682 ms, hiển thị lần lượt 1.433 ms và 2.612 ms khi làm tròn.
- **KPI theo micro-batch** đọc `streaming/streaming_benchmark_v2.csv`. Throughput hiển thị cho warmup và forecast với hai màu. p50/p95 theo batch chỉ có ở forecast vì warmup chưa sinh dự báo.

## Dữ liệu và chỉ số

- **Batch Forecast:** Seasonal Naive/ETS ghép hàng NPY theo `series_order.csv`, ngày theo manifest và actual theo ID/ngày. PyArrow lọc ETL theo cửa hàng, ID và khoảng ngày. Dự báo ETS được giữ nguyên.
- **Streaming benchmark:** Giữ phase gốc (`test` của v1, `forecast` của v2). Throughput là dòng nhận vào chia cho thời gian xử lý batch, gồm ghi Parquet ở batch có dự báo. Latency p50/p95 tính theo batch, từ dấu thời gian producer đến sau suy luận và trước khi ghi Parquet. V1 dự báo ngày d, v2 dự báo d+28. Màn hình ghi model, CSV đang đọc và múi giờ UTC của batch.
- **Forecast Streaming:** V1 dùng cột `sales` cùng ngày `date`. V2 tách `date` là ngày sự kiện và `target_date` là ngày đích. Khi Replay từ CSV có `y_true`, Dashboard dùng doanh số đi kèm ngày đích. Nếu thiếu cột đó, Dashboard ghép actual từ ETL theo cửa hàng, ID và ngày đích. Rolling MAE cần bảy ngày lịch liên tục có cặp actual/forecast hợp lệ. Thiếu cả CSV dự báo và Parquet chỉ làm ẩn biểu đồ dự báo Streaming, còn benchmark tiếp tục hoạt động.
- **Hoàn chỉnh batch:** Nút Làm mới đọc lại file đang chọn. Ứng dụng chỉ đọc các dòng CSV đã kết thúc, từ chối CSV có batch trùng hoặc nhiều model, và chỉ nhận Parquet khi tên file khớp batch ID, footer có đúng số dòng và schema đúng phiên bản. Nếu Parquet có cột batch ID, nội dung cột cũng phải khớp. CSV và Parquet cần được bàn giao theo đúng cùng lượt vì output gốc chưa có run ID bên trong.

## Kiểm thử

Trong môi trường Dashboard, cài `pytest==9.2.0`. Từ repo root chạy `python -m pytest -p no:cacheprovider dashboard/tests`. Để kiểm thử trên dữ liệu thật, đặt:

- `M5_DASH_TEST_BASELINE`, `M5_DASH_TEST_ACTUAL`, `M5_DASH_TEST_BENCHMARK` trỏ vào Full Baseline, ETL Parquet và CSV v1.
- `M5_DASH_TEST_DATA` trỏ vào `data/m5` để đối chiếu doanh số gốc qua calendar.
- `M5_DASH_TEST_STREAM_CSV` trỏ tới `streaming_forecasts_v2_ca1.csv` để kiểm thử toàn bộ CSV bàn giao, bao gồm đối chiếu với parity, ETL và giao diện Replay.

Bộ test v2 đọc hai CSV và 100 dòng parity trên main. Test footer tạo các bản sao tạm từ mẫu parity thật, phục vụ kiểm thử và không làm nguồn dữ liệu cho Dashboard.

## Chạy cùng Streaming v2

Live đọc CSV benchmark và Parquet của cùng một thư mục lượt. Tab tự kiểm tra theo chu kỳ cấu hình. Batch dự báo đi vào KPI và biểu đồ sau khi CSV đã có dòng hoàn chỉnh và Parquet có footer, schema, số dòng và latency p50/p95/max khớp. Warmup chỉ có hàng benchmark. Batch trùng làm Dashboard báo lỗi nguồn. Dùng topic, checkpoint và thư mục mới cho một lượt mới.

### Chuẩn bị dữ liệu, model và một lượt riêng

- Dùng repo có `streaming/spark_streaming_v2.py`, Compose với Kafka và Spark 3.5.1, cùng Python có LightGBM. Job Spark cần tải được gói connector Kafka 3.5.1 cho Scala 2.12 nếu môi trường chưa có cache.
- Mount `sales_train_evaluation.csv`, `calendar.csv` và `sell_prices.csv` dưới `/data/m5`. Producer đọc Batch ETL Parquet đã có ở `/work/parquet/m5_sales_long`. Dùng đường dẫn host tương ứng với bind mount `WORK_DIR` của service Spark.
- Nhận từ B model LightGBM đã huấn luyện cho `streaming/table1_s28.py`, gồm đúng tập và thứ tự feature. Đặt `lightgbm_43s28.txt` dưới `work/models/` hoặc cập nhật `MODEL_PATH` trỏ tới file B bàn giao trong container. Ghi lại SHA-256 model và SHA mã nguồn dùng cho nghiệm thu.
- Mỗi lượt dùng topic mới, thư mục output mới, checkpoint mới và một CSV benchmark mới. Cùng một thư mục lượt chứa cả CSV lẫn Parquet. Output hiện tại chưa có run ID nội tại để Dashboard tự xác nhận hai nguồn cùng lượt.

### Lượt thử do B vận hành

Chạy từ repo root khi Kafka và Spark của nhóm đã sẵn sàng. Ví dụ dưới đây dùng đường dẫn mount mặc định `./work:/work`. Nếu dùng `WORK_DIR` khác, dùng thư mục host tương ứng ở bước mở Dashboard.

```powershell
$runId = Get-Date -Format 'yyyyMMdd-HHmmss'
$topic = "sales_raw_v2_$runId"
$runContainer = "/work/live/$runId"
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:9092 --create --topic "$topic" --partitions 1 --replication-factor 1
docker compose exec -e "KAFKA_TOPIC=$topic" -e "STORES=CA_1" -e "STARTING_OFFSETS=earliest" -e "MODEL_PATH=/work/models/lightgbm_43s28.txt" -e "OUT_DIR=$runContainer/forecasts" -e "BENCHMARK_CSV=$runContainer/streaming_benchmark_v2.csv" -e "CHECKPOINT_DIR=$runContainer/checkpoint" -w /home/jovyan/project spark spark-submit streaming/spark_streaming_v2.py
```

Sau khi consumer đã sẵn sàng, dùng đúng giá trị `$topic` ở terminal khác. Producer cần bắt đầu từ 01/11/2015 để đủ lịch sử cho các dự báo đích 25/04–22/05/2016.

```powershell
docker compose exec -w /home/jovyan/project spark python streaming/kafka_producer.py --topic "$topic" --store CA_1 --start-date 2015-11-01 --end-date 2016-04-24
```

Trong terminal Dashboard, từ `dashboard/` đặt `$work` trỏ tới thư mục host đang mount vào `/work`, `$runId` bằng giá trị của lượt trên và `$python` trỏ tới venv Dashboard. Đặt `$actual` trỏ tới ETL Parquet có cột `date` và `sales`, phân vùng `store_id`.

```powershell
$run = Join-Path $work "live/$runId"
& $python -m streamlit run app.py --server.address 127.0.0.1 -- --live-run "$run" --live-refresh-seconds 5 --actual "$actual"
```

Chọn **Streaming → Live** và giữ tab mở. Nếu muốn chuyển sang Replay trong cùng phiên, có thể truyền thêm `--streaming-forecast-csv` lúc khởi động. Replay có cấu hình nguồn riêng.

Khi nguồn actual xác nhận doanh số đã có tới một ngày đích, ghi ngày đó theo ISO `YYYY-MM-DD` vào `actual-observed-through.txt` trong thư mục lượt. Cập nhật file sau khi dữ liệu tương ứng đã sẵn sàng. Nếu file thiếu hoặc sai định dạng, Live vẫn hiển thị dự báo và ẩn actual cùng các chỉ số sai số. Dashboard lọc actual theo `target_date <= mốc`. Dùng ngày đã xác nhận của nguồn actual, vì producer dự báo ngày d+28 và kết thúc ngày sự kiện trước cửa sổ actual.

### Nghiệm thu Live

1. Mở một tab Dashboard ở chế độ Live và giữ nguyên tab trong lúc B chạy job. Ghi lại batch đang hiển thị và thời điểm quan sát.
2. Chờ batch forecast kế tiếp. Đối chiếu một dòng CSV hoàn chỉnh với `batch_<batch_id>.parquet`, gồm tên file, schema và số dòng `rows_scored`. Ghi lại batch ID, thời điểm hoàn tất, throughput và p50/p95. Nếu thực hiện thử nghiệm file đang ghi dở, dùng thư mục thử riêng.
3. Giữ nguyên tab và quan sát Dashboard tự tăng batch ID, cập nhật KPI và bổ sung điểm forecast của một chuỗi có trong batch. Ghi thời gian từ khi artifact hoàn chỉnh đến khi giao diện thay đổi. Đối chiếu KPI với hàng CSV của batch đó. Kiểm tra bộ chọn cửa hàng và chuỗi giữ nguyên sau lần tự cập nhật.
4. Xác minh khi chưa có mốc actual thì phần actual, MAE và Rolling MAE đều trống. Khi có mốc, kiểm tra biểu đồ không có actual sau mốc và Rolling MAE chỉ xuất hiện trên cửa sổ đủ 7 ngày. Kiểm tra giao diện ghi Live và các nguồn dữ liệu thuộc cùng lượt.
5. Lưu bằng chứng gồm SHA nguồn, SHA model, topic và ID lượt, batch trước/sau, hai hàng CSV tương ứng, điểm forecast của chuỗi và ảnh hoặc đoạn quay Dashboard tự cập nhật.

Các kiểm thử với fixture xác minh logic đọc batch, cache và mốc actual. Kết quả nghiệm thu cần được ghi riêng sau khi B chạy pipeline thật.

## Xử lý lỗi thường gặp

| Hiện tượng | Cách kiểm tra |
|---|---|
| Streamlit thiếu thư viện hoặc không áp dụng theme | Kích hoạt venv đã cài `requirements.lock.txt` và chạy từ `dashboard/`. |
| Replay CSV báo lệch `rows_scored` hoặc latency | Chọn benchmark của chính lượt đã xuất CSV dự báo. Kiểm tra tên cột, đúng v2 và không trộn nhiều lượt. |
| Benchmark trống hoặc chỉ có warmup | Kiểm tra đường dẫn bind mount, topic, log consumer, thời gian warmup, model và các ngày đầu vào. Chờ dòng CSV đầu tiên hoàn chỉnh. |
| Benchmark đã ghi nhưng KPI Live chưa tăng | Kiểm tra `batch_<id>.parquet`, footer, schema, `rows_scored` và latency của chính lượt. Đợi hết một chu kỳ làm mới sau khi file hoàn tất. |
| CSV báo trùng batch | Kiểm tra topic, checkpoint, thư mục output và CSV của lượt. Khởi tạo đường dẫn riêng cho một lượt mới nếu đã dùng lại tên cũ. |
| Có forecast nhưng thiếu actual hoặc MAE | Kiểm tra `y_true` của CSV Replay hoặc đường dẫn Parquet ETL. Đối chiếu ID, cửa hàng, `target_date` và số ngày liên tục. Khi kiểm tra Live, cung cấp mốc actual hợp lệ. |
| Consumer báo thiếu model hoặc sai feature | Kiểm tra `MODEL_PATH` trong container, hash model và thứ tự feature của model v2 với B. |
