# Chạy EDA, baseline và evaluator bằng Docker

Chạy từ repository root.
Python 3.11.18, Linux/amd64 trong service `spark` là runtime đã kiểm chứng;
đặt ba CSV vào `data/m5/`.
Trong container luôn dùng `/data/m5/` (phân biệt hoa/thường).

`requirements.txt` ghim dependency trực tiếp; `requirements.lock.txt` ghim đủ
113 distribution từ runtime đã kiểm chứng, gồm cả dependency gián tiếp và
công cụ đóng gói. Dockerfile cài cả hai file và chạy `pip check`; không tự nâng
package khi chạy lại. Digest base image được ghim ngay trong `Dockerfile`.
APT chưa khóa snapshot, lock chưa gồm hash wheel; không tuyên bố build tương
lai giống từng byte.

Lệnh dưới đây không xóa container/image/volume. Chỉ start/build khi được phép.

```powershell
docker version
docker info
docker ps
docker compose config --quiet
docker compose --env-file .env.light config --quiet
docker compose up -d --build --no-deps --no-recreate spark
$Ie212Run = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
$Ie212Out = "work/replay-$Ie212Run"
docker compose exec -T -w /home/jovyan/project spark python -m pip check
docker compose exec -T -e OPENBLAS_NUM_THREADS=1 -w /home/jovyan/project spark python -m pytest -q -rs --junitxml="$Ie212Out/pytest.xml"
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
```

Không có `.env` thì Compose mount `./data` tới `/data` và `./work` tới `/work`.
`.env.light` dùng cùng đường dẫn tương đối, chỉ giảm giới hạn RAM. Nếu máy có
`.env` hoặc biến môi trường riêng, kiểm tra đường dẫn đã resolve bằng
`docker compose config` trước khi chạy. Thư mục con chứa CSV là `m5` viết thường,
thống nhất với hướng dẫn Docker và notebook mẫu.

`--no-recreate` giữ nguyên container đang có: build mới không tự thay runtime
của container cũ. Không cài đè package hay recreate container đang giữ bằng
chứng mà chưa kiểm tra. Có thể kiểm tra phiên bản bằng `python -m pip freeze --all`
trong container, so với lockfile. Chưa kiểm chứng full ETS dưới giới hạn RAM
của `.env.light`; không tự giảm phạm vi ETS nếu thiếu tài nguyên.

Dừng nếu lệnh kiểm tra thất bại. Không chạy full khi tests hoặc smoke chưa đạt.
Các biến `$Ie212Run`, `$Ie212Out` dùng trong cùng phiên PowerShell bên dưới.

## Smoke trước full

Dùng thư mục output mới cho mỗi lần chạy; không ghi đè bằng chứng cũ.

```powershell
docker compose exec -T -e OPENBLAS_NUM_THREADS=1 -w /home/jovyan/project spark python -m scripts.run_eda --data-dir /data/m5 --output-dir "$Ie212Out/eda-smoke"
if ($LASTEXITCODE -ne 0) { throw 'EDA smoke failed' }
docker compose exec -T -e OPENBLAS_NUM_THREADS=1 -w /home/jovyan/project spark python -m scripts.run_baselines --data-dir /data/m5 --scope smoke --workers 4 --output-dir "$Ie212Out/baseline-smoke"
if ($LASTEXITCODE -ne 0) { throw 'Baseline smoke failed' }
```

Smoke chỉ dùng 4 chuỗi sales đầu tiên, không đại diện kết quả full.
Kiểm tra trường `status` trong `manifest.json` của cả hai phải là `PASS`
trước bước tiếp theo.

```powershell
if ((Get-Content "$Ie212Out/eda-smoke/manifest.json" -Raw | ConvertFrom-Json).status -ne 'PASS') { throw 'EDA smoke failed' }
if ((Get-Content "$Ie212Out/baseline-smoke/manifest.json" -Raw | ConvertFrom-Json).status -ne 'PASS') { throw 'Baseline smoke failed' }
docker compose exec -T -e OPENBLAS_NUM_THREADS=1 -w /home/jovyan/project spark jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=3600 --output eda_m5_executed.ipynb --output-dir "$Ie212Out" notebooks/eda_m5.ipynb
if ($LASTEXITCODE -ne 0) { throw 'Full EDA failed' }
docker compose exec -T -e OPENBLAS_NUM_THREADS=1 -w /home/jovyan/project spark python -m scripts.run_baselines --data-dir /data/m5 --scope full --smoke-evidence "$Ie212Out/baseline-smoke/manifest.json" --workers 8 --output-dir "$Ie212Out/baseline-full"
if ($LASTEXITCODE -ne 0) { throw 'Full baseline failed' }
```

Notebook gốc không bị ghi đè. Full giữ toàn bộ chuỗi và cấu hình ETS(A,N,A),
chu kỳ 7, không xu hướng; không tự đổi mô hình, clip dự báo hay loại fit lỗi.
ETS có thể lâu; nếu fit lỗi, xem `fits.csv`; kết quả khi đó không bao phủ đủ
chuỗi. Số worker chỉ đổi cách song song hóa, không đổi mô hình.

## Giao diện đánh giá chung

`evaluation.M5Evaluator` nhận metadata, history, ngày train, 28 ngày forecast,
vector doanh thu lịch sử. `evaluate_frames(actual, predicted)` dùng khóa
`series_id,date`, các cột `y_true` và `y_pred`. Row order không ảnh hưởng kết quả.
RMSE/MAE tính trên mọi ô chuỗi–ngày; RMSSE tổng hợp là trung bình RMSSE chuỗi
đáy; WRMSSE dùng 12 mức và trọng số riêng từng fold. Scale bằng 0 bị báo lỗi,
không tự thêm epsilon. Giá thiếu khi doanh số dương chặn tính trọng số; doanh
số 0 đóng góp doanh thu 0 mà không sửa bảng giá thô.

```powershell
docker compose exec -T -e OPENBLAS_NUM_THREADS=1 -w /home/jovyan/project spark python -m scripts.evaluate --data-dir /data/m5 --predictions work/predictions.csv --window test --output-dir "$Ie212Out/evaluate"
```

Validation: 28/03–24/04/2016, train đến 27/03. Test: 25/04–22/05/2016,
fit lại trên lịch sử đến 24/04. Các ngày phải được kiểm tra từ CSV calendar
và header sales. Không dùng doanh số/giá của horizon để fit hoặc tính trọng số.

`work/predictions.csv` phải do mô hình cung cấp, gồm `series_id,date,y_pred`
cho đủ chuỗi và 28 ngày của cửa sổ đã chọn; không dùng đường dẫn ví dụ nếu file
chưa tồn tại. `series_id` phải khớp metadata của CSV sales. CLI tự lấy actual
từ dữ liệu gốc. LightGBM/LSTM có thể dùng cùng giao diện, không có scorer riêng.

## Nguồn dữ liệu và provenance

Nguồn được chọn là [Kaggle M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data).
Cần `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`; không dùng
`sales_train_validation.csv` làm nguồn doanh số cho workflow này. Người cung cấp
cần xác nhận URL tải thực tế, ngày tải, archive/version và điều khoản sử dụng;
những thông tin đó hiện chưa được xác minh. Không suy ngày tải từ timestamp file.
Manifest của từng lần chạy ghi dung lượng và SHA-256 đầu vào. EDA chỉ quan sát,
không sửa dữ liệu gốc hoặc điền thiếu. Notebook là nguồn số liệu thống nhất.

## Kết quả đầu ra và lưu ý sử dụng

- EDA: notebook đã chạy, `summary.csv`, `column_description.csv`, 8 PNG,
  `observations.md`, manifest có hash.
- Baseline: CSV `model,rmse,mae,wrmsse,...`, per-series/level metrics, dự báo
  NPY theo `series_order.csv` và ngày trong manifest, chẩn đoán ETS.
- Test: JUnit XML tại `$Ie212Out/pytest.xml`.
- Đầu vào CSV phải được cung cấp riêng; tạo output bằng các lệnh trên.
  Dữ liệu và output trong `work/` không được phân phối kèm mã nguồn.
- Mật khẩu PostgreSQL/token Jupyter có sẵn trong cấu hình là giá trị demo local,
  không phải thông tin xác thực production. Không đưa secret thực vào file chia sẻ.
