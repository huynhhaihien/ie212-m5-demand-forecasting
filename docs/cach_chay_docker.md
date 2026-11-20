# IE212 - Dự báo nhu cầu bán lẻ (M5) với Spark + Kafka

## Cách chạy (môi trường Docker)

Môi trường: Spark/PySpark 3.5.1 (Python 3.11, Java 17), Kafka 3.7.0 (KRaft, 1 broker), JupyterLab.
Đã kiểm tra trên Windows 10 Home, RAM 20 GB, Docker Desktop 4.99 (Engine 29.9.3, Compose v5.7.0), WSL2.

### 1. Yêu cầu
- Docker Desktop (bật WSL2). Kiểm tra: `docker --version`, `docker compose version`, `docker run hello-world`.
- RAM cấp cho Docker khoảng 8 GB (máy 16 GB trở lên). Tạo file `%USERPROFILE%\.wslconfig`:
  ```
  [wsl2]
  memory=8GB
  swap=4GB
  ```
  rồi chạy `wsl --shutdown` và mở lại Docker Desktop. Máy 8 GB: dùng `memory=4GB`, `swap=6GB` và cấu hình nhẹ (mục 3).
- Ổ C còn ít chỗ: cài Docker Desktop sang ổ khác bằng
  `"Docker Desktop Installer.exe" install --user --accept-license --installation-dir=D:\Docker\app --wsl-default-data-root=D:\Docker\data`

### 2. Chuẩn bị dữ liệu và file cấu hình
1. Tạo thư mục dữ liệu và kết quả trên máy bạn, ví dụ `D:\Docker\IE212\data\m5` và `D:\Docker\IE212\work`.
2. Copy 5 file M5 (`calendar.csv`, `sales_train_evaluation.csv`, `sales_train_validation.csv`, `sample_submission.csv`, `sell_prices.csv`) vào `...\data\m5`. Dữ liệu KHÔNG đưa vào Git.
3. Tạo file `.env` trong thư mục gốc repo bằng PowerShell (không tải file, vì Windows hay đổi `.env` thành `env`):
   ```powershell
   @"
   DATA_DIR=D:/Docker/IE212/data
   WORK_DIR=D:/Docker/IE212/work
   SPARK_MEM_LIMIT=6g
   KAFKA_MEM_LIMIT=1536m
   KAFKA_HEAP=-Xms512m -Xmx1g
   "@ | Set-Content -Path .env -Encoding ascii
   ```
   Đường dẫn dùng dấu `/`. Mỗi người sửa `DATA_DIR`, `WORK_DIR` cho máy mình.
4. Kiểm tra: `docker compose config | Select-String "source:"` phải thấy đúng hai đường dẫn trên.

### 3. Chạy
```
docker compose up -d
docker compose ps
```
Lần đầu build image Spark (tải Python, Java, pip) nên lâu. Phải thấy `ie212-kafka` và `ie212-spark` đều `running`.
Máy 8 GB: `docker compose --env-file .env.light up -d`.

| Dịch vụ | Địa chỉ | Ghi chú |
|---|---|---|
| JupyterLab | http://127.0.0.1:8888/lab?token=ie212 | Dùng `127.0.0.1` (một số máy không vào được `localhost`) |
| Spark UI | http://127.0.0.1:4040 | Chỉ có khi đang chạy một SparkSession |
| Kafka (từ máy bạn) | localhost:9094 | Trong container dùng `kafka:9092` |

Notebook lưu trong thư mục gốc repo (được mount, không mất khi tạo lại container).

### 4. Kiểm tra nhanh
Kafka (trong thư mục gốc repo):
```
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --create --topic test --bootstrap-server kafka:9092
docker compose exec kafka /opt/kafka/bin/kafka-console-producer.sh --topic test --bootstrap-server kafka:9092
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --topic test --bootstrap-server kafka:9092 --from-beginning --timeout-ms 5000
```
Spark (notebook Python 3):
```python
from pyspark.sql import SparkSession
spark = SparkSession.builder.master("local[2]").appName("test").getOrCreate()
print(spark.version)                                      # 3.5.1
print(spark.read.csv("/data/m5/calendar.csv", header=True).count())   # 1969
df = (spark.read.format("kafka").option("kafka.bootstrap.servers", "kafka:9092")
      .option("subscribe", "test").option("startingOffsets", "earliest").load())
df.selectExpr("CAST(value AS STRING) AS value").show()
```
Gói kết nối Kafka (`spark-sql-kafka-0-10_2.12:3.5.1`) được nạp qua biến `PYSPARK_SUBMIT_ARGS` trong `docker-compose.yml`; phiên bản phải trùng phiên bản Spark.

### 5. Dừng
- `docker compose stop`: dừng, giữ container và tin nhắn Kafka.
- `docker compose down`: dừng và xóa container (mất topic Kafka, không mất dữ liệu trên ổ đĩa).
- Không dùng nữa thì thoát Docker Desktop để giải phóng RAM.

### 6. Lỗi thường gặp
| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| `failed to connect to the docker API` | Docker Desktop chưa chạy, mở lên và đợi biểu tượng xanh |
| `mkdir ... Access is denied` khi Docker khởi động | Thư mục tạo bằng PowerShell admin: `icacls "<thư mục>" /grant "<user>:(OI)(CI)F" /T` |
| `docker: not recognized` | Mở cửa sổ PowerShell mới sau khi cài Docker |
| `/data` trống trong container | `.env` không được đọc (bị đổi tên thành `env`); tạo lại theo mục 2 |
| `PATH_NOT_FOUND ... /data/m5/...` | Dữ liệu chưa nằm trong `DATA_DIR\m5` |
| `localhost:8888` không vào được | Dùng `127.0.0.1:8888` |
| `Failed to find data source: kafka` | Gói Kafka chưa nạp: Kernel, Restart Kernel |
| Timeout khi tải image từ `quay.io` | Không dùng image đó; Spark được build từ `Dockerfile` (Docker Hub + pip) |

Không đưa `.env`, dữ liệu M5 và file zip lên Git (thêm vào `.gitignore`).
