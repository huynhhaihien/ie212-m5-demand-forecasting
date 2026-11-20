# Quy tắc làm việc nhóm (IE212 - M5 Demand Forecasting)

Áp dụng cho cả người và AI. Nếu dùng AI hỗ trợ, đưa file này cho AI đọc trước khi tạo nhánh, commit hay PR.

## 1. Không push thẳng vào `main`
Mọi thay đổi đi qua: nhánh riêng, commit, Pull Request, người khác review, rồi Merge.

## 2. Đặt tên nhánh: `type/mo-ta-ngan`
Chữ thường, tiếng Anh, không dấu, nối bằng dấu gạch ngang.

| Type | Dùng khi | Ví dụ |
|---|---|---|
| `feat` | thêm chức năng, môi trường, bước mới | `feat/docker-env` |
| `fix` | sửa lỗi | `fix/kafka-port` |
| `docs` | chỉ sửa tài liệu, README, báo cáo | `docs/run-guide` |
| `chore` | việc lặt vặt: cấu hình, .gitignore, dọn file | `chore/gitignore` |

## 3. Commit message: `type: mô tả`
- Cùng bộ type với tên nhánh, mô tả ngắn, tiếng Anh, viết thường, không dấu chấm cuối.
- Ví dụ: `feat: add docker environment for spark and kafka`, `fix: correct kafka advertised listener`.
- Không thêm dòng `Co-Authored-By` hay tên công cụ AI vào commit.
- Mỗi commit làm một việc.

## 4. Pull Request
- Tiêu đề giống commit chính: `type: mô tả`.
- Điền đủ mẫu PR (GitHub tự hiện ra).
- Nhờ một người khác trong nhóm review; không tự merge PR của mình khi chưa có người xem.
- Người review chạy lại theo hướng dẫn nếu PR thay đổi môi trường hoặc code chạy được.

## 5. Không đưa lên Git
`.env`, `env`, dữ liệu M5 (csv, zip), thư mục `work/`, file Parquet, model. Xem `.gitignore`.
Trước khi commit chạy `git status` và kiểm tra danh sách file.
