# Tài liệu tham khảo và phương pháp IE212

## 1. Giới thiệu

Tài liệu nghiên cứu liên quan của đồ án dự báo doanh số bán lẻ trên Spark và
Kafka, gồm danh mục, metadata, phương pháp, vai trò và giới hạn kiểm chứng.

Mã **R1–R10** là khóa danh mục IEEE; mã **#17/#18/#43** là quy ước kế hoạch
do nhóm xác nhận, không phải số do nhà xuất bản cấp. Khi ghép báo cáo, đánh
số IEEE theo thứ tự xuất hiện và cập nhật đồng bộ.

Provenance dữ liệu M5 xem [hướng dẫn chạy](../docs/huong_dan_chay_eda_baseline.md).
PDF và output không được phân phối kèm tài liệu này.

## 2. Danh mục IEEE R1–R10

R1–R4 là nguồn nền; R5–R7 là ba bài bổ sung về M5 ngoài bộ ba chính;
R8–R10 là ba bài chính.

[R1] S. Makridakis, E. Spiliotis, and V. Assimakopoulos, “M5 accuracy competition: Results, findings, and conclusions,” *International Journal of Forecasting*, vol. 38, no. 4, pp. 1346–1364, 2022, doi: [10.1016/j.ijforecast.2021.11.013](https://doi.org/10.1016/j.ijforecast.2021.11.013).

[R2] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, “LightGBM: A Highly Efficient Gradient Boosting Decision Tree,” in *Advances in Neural Information Processing Systems*, vol. 30, 2017, pp. 3146–3154. [Proceedings chính thức](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), [metadata chính thức xác nhận trang](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Metadata.json). DOI: UNVERIFIED, không thấy trong metadata đã đọc; issue không áp dụng.

[R3] M. Zaharia et al., “Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing,” in *9th USENIX Symposium on Networked Systems Design and Implementation (NSDI 12)*, 2012, pp. 15–28. [USENIX](https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/zaharia). Volume/issue không áp dụng; DOI chưa xác minh.

[R4] J. Kreps, N. Narkhede, and J. Rao, “Kafka: a Distributed Messaging System for Log Processing,” in *NetDB*, Athens, Greece, 2011. [PDF của tác giả do Microsoft Research lưu trữ](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/09/Kafka.pdf), [chương trình hội thảo chính thức](https://www.microsoft.com/en-us/research/event/netdb-2011/program/). Trang proceedings/DOI: UNVERIFIED; PDF có 7 trang nhưng không dùng số trang PDF để tự gán pagination của proceedings. Volume/issue không áp dụng.

[R5] E. Theodorou, S. Wang, Y. Kang, E. Spiliotis, S. Makridakis, and V. Assimakopoulos, “Exploring the representativeness of the M5 competition data,” *International Journal of Forecasting*, vol. 38, no. 4, pp. 1500–1506, 2022, doi: [10.1016/j.ijforecast.2021.07.006](https://doi.org/10.1016/j.ijforecast.2021.07.006).

[R6] Z. Chen, A. Gaba, I. Tsetlin, and R. L. Winkler, “Evaluating quantile forecasts in the M5 uncertainty competition,” *International Journal of Forecasting*, vol. 38, no. 4, pp. 1531–1545, 2022, doi: [10.1016/j.ijforecast.2022.03.004](https://doi.org/10.1016/j.ijforecast.2022.03.004).

[R7] E. Chiew and S. S. Choong, “A solution for M5 Forecasting - Uncertainty: Hybrid gradient boosting and autoregressive recurrent neural network for quantile estimation,” *International Journal of Forecasting*, vol. 38, no. 4, pp. 1442–1447, 2022, doi: [10.1016/j.ijforecast.2022.01.009](https://doi.org/10.1016/j.ijforecast.2022.01.009).

[R8] T. Singh, R. Kalra, S. Mishra, Satakshi, and M. Kumar, “An efficient real-time stock prediction exploiting incremental learning and deep learning,” *Evolving Systems*, vol. 14, no. 6, pp. 919–937, 2023, doi: [10.1007/s12530-022-09481-x](https://doi.org/10.1007/s12530-022-09481-x).

[R9] T. Weng, W. Liu, and J. Xiao, “Supply chain sales forecasting based on lightGBM and LSTM combination model,” *Industrial Management & Data Systems*, vol. 120, no. 2, pp. 265–279, 2020, doi: [10.1108/IMDS-03-2019-0170](https://doi.org/10.1108/IMDS-03-2019-0170).

[R10] W. Zeng et al., “An Incremental Learning Framework for Industrial Time Series Prediction With Sample-Importance-Aware Replay and Performance-Driven Iterative Ensemble,” *Concurrency and Computation: Practice and Experience*, vol. 37, nos. 27–28, Art. no. e70406, 2025, doi: [10.1002/cpe.70406](https://doi.org/10.1002/cpe.70406).

## 3. Ánh xạ mã kế hoạch

| Mã nhóm | Mã IEEE | Bài đã chốt | Đối chiếu kế hoạch |
|---|---|---|---|
| #17 | R10 | Zeng et al. (2025), Incremental Learning Framework | Học tăng dần; phù hợp Bước 5 và Bước 9 |
| #18 | R8 | Singh et al. (2023), Incremental Learning and Deep Learning | Học tăng dần; phù hợp Bước 5 và Bước 9 |
| #43 | R9 | Weng et al. (2020), LightGBM–LSTM | Phù hợp nguồn mô hình tại Bước 7/8/9B/12 |

R1 — M5 Accuracy chỉ là nguồn nền dataset/WRMSSE, không gán #17/#18.
Ánh xạ mã không chứng minh đã đọc đủ toàn văn hoặc tái lập phương pháp.

## 4. Thông tin xuất bản và nguồn chính thức

Tên bài, tạp chí, tập/số, năm, trang hoặc Article Number và DOI xem duy nhất
tại danh mục ở mục 2. Cả ba bài chính đã xuất bản trong tập/số chính thức,
không dựa riêng vào preprint. Các trường bổ sung được bảo toàn dưới đây:

| Mã | Tác giả đầy đủ theo thứ tự | Nhà xuất bản | Online / thời điểm tập, số |
|---|---|---|---|
| R8 | Tinku Singh; Riya Kalra; Suryanshi Mishra; Satakshi; Manish Kumar | Springer Nature; imprint Springer-Verlag GmbH Germany | Online và Version of record: 21/12/2022; số tháng 12/2023 |
| R9 | Tingyu Weng; Wenyang Liu; Jun Xiao | Emerald Publishing Limited | Online: 20/09/2019; số: 22/01/2020; Research Article |
| R10 | Wei Zeng; Yiming Zhang; Guodong Yi; Shuyou Zhang; Zili Wang; Yangjian Ji; Hongchao Wang | Wiley / John Wiley & Sons | First published: 03/11/2025; số: 25/12/2025; RESEARCH ARTICLE |
| R1 — nguồn nền | Spyros Makridakis; Evangelos Spiliotis; Vassilios Assimakopoulos | Elsevier | Số tháng 10–12/2022; ngày online UNVERIFIED |

Satakshi giữ nguyên tên hiển thị, không tự thêm họ. R10 dùng `et al.` trong
IEEE cho bảy tác giả; metadata ghi đủ thứ tự. R10 dùng **e70406**, không tự
thêm khoảng trang. R1/R8/R9 dùng khoảng trang nên Article Number không áp
dụng trong trích dẫn. Năm online/copyright/chuỗi DOI không thay năm tập/số.

| Mã | Trang nhà xuất bản và mức đã đọc | Giới hạn kiểm chứng |
|---|---|---|
| R8 | [Springer](https://link.springer.com/article/10.1007/s12530-022-09481-x), [mục lục 14(6)](https://link.springer.com/journal/12530/volumes-and-issues/14-6); đã đọc §3–4 và kết luận từ PDF local khớp DOI/tác giả | [Toàn văn do nhà xuất bản cung cấp trên PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9769488/) truy cập được; metadata ahead-of-print của PMC không thay thế tập/số Springer |
| R9 | [Emerald](https://www.emerald.com/imds/article/120/2/265/186166/Supply-chain-sales-forecasting-based-on-lightGBM), [URL nhóm cung cấp](https://www.emerald.com/imds/article-abstract/120/2/265/186166/Supply-chain-sales-forecasting-based-on-lightGBM?redirectedFrom=fulltext); đã đọc §3.2, §4 và kết luận từ PDF local khớp DOI/tác giả/tập/số/trang | Trang web cung cấp metadata/abstract; toàn văn cần quyền truy cập |
| R10 | [Wiley](https://onlinelibrary.wiley.com/doi/10.1002/cpe.70406), [URL nhóm cung cấp](https://onlinelibrary.wiley.com/doi/abs/10.1002/cpe.70406); đã đọc metadata, ABSTRACT, Data Availability và How to cite | URL abs có lúc không mở trực tiếp; URL full chuyển về abstract; chưa đọc phương pháp/thí nghiệm toàn văn, không dùng PDF Wiley local |
| R1 | [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0169207021001874); metadata, abstract và đoạn §4 qua kết quả lập chỉ mục trang Elsevier | Mở HTML/PDF trực tiếp trả HTTP 403; chưa đọc toàn văn liên tục |
| R5–R7 | [R5](https://www.sciencedirect.com/science/article/pii/S0169207021001175), [R6](https://www.sciencedirect.com/science/article/pii/S0169207022000449), [R7](https://www.sciencedirect.com/science/article/pii/S0169207022000097); metadata từ kết quả trang nhà xuất bản, nội dung ở mức abstract | ScienceDirect chặn HTTP 403; cần toàn văn trước khi dùng chi tiết phương pháp |
| R2–R4 | Proceedings NeurIPS và metadata R2; abstract/metadata USENIX R3; PDF tác giả và chương trình NetDB R4, link ở mục 2 | Nguồn chính thức truy cập được; DOI R2/R3, trang proceedings và DOI R4 còn UNVERIFIED |

Ba DOI chính đã được đối chiếu với trường DOI nhà xuất bản. Giới hạn truy cập
ở bảng trên không chứng minh DOI sai. UNVERIFIED không có nghĩa là “không có
DOI”; số trang PDF không tự trở thành pagination proceedings.

## 5. Phân tích nguồn nền và ba bài chính

### R1 — M5 Accuracy, nguồn nền

R1 tổng kết cuộc thi dự báo doanh số bán lẻ Walmart trên các chuỗi có cấu
trúc phân cấp. Bài mô tả benchmark, cách đánh giá dự báo điểm và WRMSSE trong
bối cảnh M5; vì vậy đây là nền tảng để giải thích dữ liệu, bài toán và cách
đối chiếu kết quả của IE212. Đây không phải nghiên cứu incremental learning
và không mang mã #17 hoặc #18. Phần tóm tắt này dựa trên metadata, abstract và
đoạn nội dung được lập chỉ mục; HTML/PDF toàn văn chưa được đọc liên tục.

### R10 — #17, Zeng et al.

Tóm tắt **mức abstract Wiley**, chưa thay thế đọc toàn văn:

1. Nghiên cứu dự báo chuỗi công nghiệp khi phân phối dữ liệu thay đổi.
2. Buffer replay chọn mẫu theo độ quan trọng, loss và bất định.
3. Điều chỉnh dung lượng buffer, dùng K-means giữ đa dạng mẫu.
4. EWC hạn chế quên kiến thức cũ khi huấn luyện learner.
5. Ensemble điều chỉnh trọng số theo hiệu năng và tối ưu nhiều mục tiêu.
6. Đánh giá trên dữ liệu công nghiệp và kiểm tra ngoài miền tài chính; phần đã đọc chưa chứng minh hiệu quả trên M5.

Data Availability liệt kê phát điện gió, hơi công nghiệp, vận hành lò hơi,
tiêu thụ điện và giá vàng. Split, kiến trúc, công thức, cấu hình và ablation
toàn văn chưa xác minh; không suy chúng từ tiêu đề/abstract.

### R8 — #18, Singh et al.

Nguồn: PDF xuất bản, §3–4.4 (trang in 922–926), kết luận trang 935–936.

1. Dự báo giá cổ phiếu theo khoảng 15 phút; tám mã NSE và tám mã NASDAQ, từ Zerodha và AlphaVantage.
2. Đơn biến dùng giá; đa biến thêm EMA(10), VWAP, có phân tích tương quan và độ trễ.
3. Nhánh incremental dùng hồi quy tuyến tính: dự báo mẫu tiếp theo, chờ giá thật, đánh giá rồi cập nhật trọng số.
4. Nhánh Offline–Online dùng LSTM/các biến thể và CNN/CNN–LSTM; huấn luyện tiếp sau phiên, lưu checkpoint; đánh giá RMSE/MAE/MAPE.
5. Giới hạn vận dụng: chứng khoán 15 phút khác nhu cầu M5; chi phí huấn luyện lại còn tồn tại; kết hợp deep learning và incremental là hướng phát triển, không phải bằng chứng về incremental LightGBM trên M5.

### R9 — #43, Weng et al.

Nguồn: PDF xuất bản, §3.2 trang 271–275, §4 và kết luận trang 275–278.

1. Xây dựng đặc trưng thời gian, thống kê, hàng/cửa hàng; mô tả cửa sổ thời gian trong §3.
2. LSTM học đặc trưng mức cao, đưa cùng đặc trưng thủ công vào LightGBM để hồi quy doanh số.
3. Thí nghiệm trên Rossmann, Corporación Favorita Grocery và Jollychic, không phải M5.
4. So mô hình đơn/kết hợp bằng NWRMSLE, thời gian dự báo và độ quan trọng đặc trưng.
5. Dữ liệu, horizon, phần cứng và metric khác IE212; kết quả bài không chứng minh hybrid tốt hơn trên M5 hoặc độ trễ Kafka/Spark của nhóm.

**Hybrid của Weng truyền đặc trưng LSTM vào LightGBM.** Trung bình có trọng số
giữa hai dự báo là phương pháp khác nếu nhóm chọn làm; không mô tả như tái lập
đúng bài. Không so trực tiếp NWRMSLE với WRMSSE hoặc suy thời gian trong bài
thành độ trễ hệ thống IE212.

## 6. Vai trò các nghiên cứu trong IE212

Các vị trí dưới đây là **dự kiến**, chưa chứng minh đã trích dẫn trong báo cáo.
Đọc/tóm tắt, sử dụng nguồn trong báo cáo và triển khai mô hình là ba mức bằng
chứng khác nhau.

| Mã | Kiến thức dùng và vị trí dự kiến | Khác biệt với đồ án |
|---|---|---|
| R1 | Tổng kết benchmark Walmart phân cấp, so phương pháp/baseline; thảo luận LightGBM, kết hợp và validation; dữ liệu/metric | Holdout local không tái lập leaderboard; kết quả cuộc thi không chứng minh hiệu quả IE212 |
| R2 | GOSS lấy mẫu theo gradient, EFB gộp đặc trưng loại trừ nhau; cơ sở LightGBM | Không dùng tốc độ bài để tuyên bố tốc độ IE212; chưa triển khai LightGBM |
| R3 | RDD, in-memory và khôi phục tính toán qua biến đổi; cơ sở Spark | Không phải thuật toán dự báo hoặc tài liệu đầy đủ cho Structured Streaming 3.5.1 |
| R4 | Log phân vùng, consumer/offset; cơ sở Kafka | Kiến trúc năm 2011 khác KRaft hiện dùng; không chứng minh pipeline IE212 hoạt động |
| R5 | Đặc trưng chuỗi và feature space, so M5 với Favorita và nhà bán lẻ Hy Lạp; động lực chọn dữ liệu | Không chứng minh dữ liệu local đại diện mọi bối cảnh bán lẻ |
| R6 | Đánh giá quantile theo mức phân cấp/mức quantile; nghiên cứu liên quan | Nhóm hiện chấm point forecast, chưa dự báo quantile |
| R7 | Hybrid LightGBM/DeepAR cho quantile của M5 Uncertainty; hướng mở rộng | Khác truyền đặc trưng của Weng; không phải bài #43, chưa triển khai |
| R8/#18 | Cơ chế cập nhật theo mẫu/phiên; Chương 1 liên quan, Chương 3 thiết kế cập nhật | Không đồng nhất hai nhánh của bài với ba chiến lược nhóm; chưa có implementation cập nhật |
| R9/#43 | Đặc trưng LSTM vào LightGBM; Chương 1/2 và Bước 9B tùy chọn | Hybrid còn mở rộng, chưa có kết quả nhóm |
| R10/#17 | Replay/EWC/ensemble theo abstract; Chương 1 và ý tưởng chống quên | Chưa tái lập bài, chưa có replay/EWC/ensemble hoặc kiểm chứng M5 |

R5/R6/R7 đáp ứng số lượng **ba bài bổ sung đã xuất bản**, ngoài bộ ba chính;
chỉ dùng mức abstract cho đến khi có quyền đọc và kiểm tra toàn văn.

## 7. Khoảng trống nghiên cứu và định vị đóng góp

Các nguồn trong danh mục giải quyết những miền và câu hỏi khác nhau. R1 tập
trung vào dự báo doanh số bán lẻ M5 với các chuỗi phân cấp và đánh giá
benchmark/WRMSSE. R9 nghiên cứu kết hợp đặc trưng LSTM với LightGBM trên các
bộ dữ liệu chuỗi cung ứng, dùng thiết lập và NWRMSLE riêng. R8 khảo sát dự
báo chứng khoán theo nhịp ngắn với hồi quy cập nhật theo mẫu và các nhánh
Offline–Online dùng mạng sâu. R10 nghiên cứu dự báo chuỗi công nghiệp có
phân phối thay đổi; phần hiện được xác minh mới ở mức abstract, trong đó mô
tả replay, EWC và ensemble.

Do khác biệt về dữ liệu, miền ứng dụng, horizon, thước đo và cơ chế cập nhật,
kết quả của các bài này không tự động chuyển sang M5 hoặc chứng minh hiệu quả
của mô hình trong IE212. Các tài liệu cung cấp những nền tảng riêng về M5,
LightGBM/LSTM và cập nhật mô hình; chúng chưa xác lập hiệu quả của tổ hợp cụ
thể giữa M5, Spark Batch, Kafka Streaming, LightGBM/LSTM và các chiến lược cập
nhật dự kiến của nhóm. Đóng góp và hiệu quả của tổ hợp đó cần được đánh giá
bằng các thí nghiệm có kiểm soát của IE212; hiện không kết luận tính mới hoặc
ưu thế khi chưa có kết quả tương ứng.

## 8. Đối chiếu với phương pháp nhóm dự kiến triển khai

Các khái niệm dưới đây được phân biệt để mô tả thiết kế; bảng này không chốt
thay nhóm cấu hình thí nghiệm cuối cùng. Fine-tuning có thể là một cơ chế
trong incremental learning; replay có thể giữ lại dữ liệu lịch sử đại diện,
không mặc nhiên là một chiến lược độc lập.

| Cách cập nhật | Định nghĩa | Liên hệ bài và trạng thái IE212 |
|---|---|---|
| Fixed model — mô hình cố định | Giữ nguyên tham số mô hình sau khi huấn luyện; chỉ dự báo, không cập nhật | Là đối chứng được nêu trong tài liệu kế hoạch; không đồng nghĩa với một nhánh đã chạy trong checkout |
| Full retraining — huấn luyện lại toàn bộ | Tại mốc cập nhật, huấn luyện mô hình lại bằng toàn bộ tập huấn luyện được chỉ định đến mốc đó | Cần quy định dữ liệu, cửa sổ và mốc thời gian; khác với tiếp tục từ checkpoint |
| Fine-tuning — tinh chỉnh | Tiếp tục huấn luyện mô hình đã có bằng dữ liệu mới hoặc tập dữ liệu gần đây được chọn | Singh mô tả huấn luyện tiếp sau phiên cho nhánh Offline–Online; điều đó không chứng minh fine-tuning LightGBM trên M5 |
| Incremental learning — học tăng dần | Mô hình/paradigm tiếp nhận quan sát mới theo thời gian, đồng thời quản lý kiến thức đã học | Singh có hồi quy tuyến tính cập nhật theo mẫu; R10 mô tả replay/EWC/ensemble ở mức abstract; không đồng nhất với mọi warm-start |

Bước 9 trong tài liệu kế hoạch nêu mô hình cố định, huấn luyện lại từ đầu và
tiếp tục LightGBM bằng `init_model`; đây là mô tả kế hoạch, chưa phải quyết
định cuối hoặc bằng chứng các nhánh đã được triển khai. Full retraining,
fine-tuning và incremental learning là các khái niệm khác nhau, không thay
thế một-một cho các mục trong kế hoạch. Nhóm cần tự xác định số nhánh và quy
tắc cập nhật; tài liệu này không suy ra quyết định cuối cùng.
[API LightGBM chính thức](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.train.html)
chỉ xác nhận `init_model` dùng tiếp tục huấn luyện; riêng tùy chọn này không chứng minh
cơ chế online/incremental tổng quát hoặc tương
đương cập nhật trọng số mạng sâu, replay/EWC hay hồi quy online. Trang stable
không xác nhận phiên bản cài hoặc runtime repository.

Tiêu chí nhóm dự kiến: cùng mốc thời gian, đặc trưng và evaluator; chỉ cập
nhật khi nhãn đã có; đo sai số, thời gian cập nhật/dự báo và lưu lineage mô
hình. Không gọi chấm lại dự báo frozen trên hai holdout là học tăng dần.

`models/baselines.py` có seasonal
naive và ETS(A,N,A), chu kỳ 7; `evaluation/metrics.py` có RMSE/MAE và
RMSSE/WRMSSE; `evaluation/data.py` chia cửa sổ theo thời gian;
`scripts/evaluate.py` là giao diện đánh giá chung. Repository chưa triển khai
LightGBM/LSTM/hybrid hoặc các chiến lược cập nhật mô hình.

## 9. Provenance và giới hạn tái lập

PDF đã dùng để đọc, không phân phối kèm repository:

| Nguồn | Tên file | Số trang PDF | SHA-256 |
|---|---|---|---|
| R8 | `An-efficient-real-time-stock-prediction-exploiting-incremental-learning-and-deep-learning.pdf` | 19 | `b9d7173bd0d91037dc7572e593fcda07c4794677e7895e21d2662f9b7433b165` |
| R9 | `weng2019.pdf` | 15 | `641b1e9954c9d9ccd133c74b749a6fe844eb2b1c60381b017e2b9d3a78c10c47` |

Bản đọc khớp metadata không xác minh quyền phân phối. Không phân phối PDF
hoặc trích xuất toàn văn khi chưa có quyền sử dụng phù hợp.

[Kho ban tổ chức M5](https://github.com/Mcompetitions/M5-methods) cung cấp
guide và tài nguyên đánh giá. Evaluator dùng 12 mức phân cấp, scale one-step
sau leading zeros và trọng số doanh thu 28 ngày cuối train; tests có scalar
reference và fixture tính tay.

Đối chiếu bổ trợ với [mã Nixtla](https://github.com/Nixtla/datasetsforecast/blob/302772dd5858886f09caa817fca6b7a47e84cf35/datasetsforecast/m5.py),
commit `302772dd5858886f09caa817fca6b7a47e84cf35`, SHA-256
`4b5d1a2d6c21df33cd5908f2220a36d2de5678dbcc860bee701d40aeee060c40`
(MIT, Copyright (c) 2022 Nixtla): ba fixture perfect/zero/nonuniform đã khớp
cả 12 mức và tổng với `rtol=atol=1e-12`. Đây là kiểm chứng bổ trợ đã ghi nhận;
Source, script và output đối chiếu được lưu riêng, không kèm mã nguồn này.
Tests dùng chung và cách chạy xem [hướng dẫn Docker](../docs/huong_dan_chay_eda_baseline.md).

Chưa chạy mã R của ban tổ chức hoặc đối chiếu trên bộ dữ liệu M5 đầy đủ;
fixture tổng hợp không phải thống kê EDA M5.
