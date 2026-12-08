# Detect Fake News (thời tiết, tiếng Việt)

Hệ thống kiểm tra tính xác thực của thông tin **thời tiết / thủy văn / khí hậu** bằng tiếng Việt. Với một câu hỏi hoặc tuyên bố, hệ thống truy xuất bằng chứng từ dữ liệu chính thống ([nchmf.gov.vn](https://nchmf.gov.vn)) rồi dùng LLM kết luận một trong ba nhãn:

- `REAL`: bằng chứng cùng thời gian, địa điểm, hiện tượng xác nhận tuyên bố.
- `FAKE`: bằng chứng cùng thời gian, địa điểm nêu thông tin trái với tuyên bố.
- `UNCERTAIN`: không có hoặc không đủ bằng chứng để kết luận.

Kiến trúc RAG: truy xuất chạy local (SQLite, ChromaDB, embedding HuggingFace); bước suy luận gọi **OpenAI API**.

## Luồng xử lý

**Nạp dữ liệu** (`services/sync.py::crawl_and_sync`, chạy khi khởi động `main.py`):

1. `collection/` crawl các trang trong `DEFAULT_URLS`, lưu bài vào SQLite (`data.db`).
2. `clean_data/` chuẩn hóa (chữ thường, gộp khoảng trắng) và tách từ bằng `underthesea`.
3. `chunking/` cắt chunk (`CHUNK_SIZE=150`, `CHUNK_OVERLAP=30`), không cắt giữa số thập phân.
4. `temporal/` nhận diện ngày/khoảng ngày trong từng chunk, gắn metadata thời gian (`event_date`, `temporal_expressions`, `temporal_source`).
5. `model_embedding/` embed bằng `keepitreal/vietnamese-sbert` và lưu vào ChromaDB (`chroma_db/`).

**Trả lời câu hỏi** (`main.py`):

1. `query_parser/` tách khoảng thời gian, địa điểm và câu truy vấn sạch.
2. `services/pipeline.py::search_evidence` tìm chunk gần nhất, lọc theo ngày, bỏ chunk có similarity dưới `VECTOR_DB_SCORE_THRESHOLD`. Không còn chunk nào thì kết luận `UNCERTAIN`.
3. `LLM_reasoning/` dựng prompt (câu hỏi, evidence, thông tin thời gian) và gọi OpenAI API; đầu ra là JSON `{label, reason, source_id}`.
4. Kết quả được ghi vào bảng `fact_check_logs` trong `data.db`.

Điểm "Similarity" in ra là độ gần về ngữ nghĩa giữa câu hỏi và chunk, **không phải độ tin cậy** của kết luận.

## Cài đặt

Yêu cầu Python 3.12 (đã thử trên Windows).

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirement.txt
```

Tạo file `.env` ở thư mục gốc (đã nằm trong `.gitignore`, không commit):

```
OPENAI_API_KEY=<khóa API của bạn>
```

Tên model OpenAI cấu hình ở `LLM_MODEL_ID` trong `config.py`. Câu hỏi và các đoạn evidence được gửi tới OpenAI, vì vậy đừng đưa dữ liệu nhạy cảm vào câu hỏi.

## Sử dụng

Chạy mọi lệnh từ thư mục gốc project.

```bash
python main.py                     # đồng bộ dữ liệu rồi hỏi đáp trên CLI (gõ 'exit' để thoát)
python evaluation/evaluate.py      # đánh giá trên evaluation/test.csv, dùng corpus hiện có
python evaluation/evaluate.py --sync   # crawl và đồng bộ trước khi đánh giá
python -m unittest tests.test_date_detection -v   # test (không tải model, không gọi API)
```

**Lưu ý dữ liệu:** `crawl_and_sync` xóa dữ liệu cũ hơn `VECTOR_DB_TIME_WINDOW_DAYS` (mặc định 2 ngày) ở cả SQLite và ChromaDB. `data.db` và `chroma_db/` không nằm trong repo; chạy `python main.py` để tạo. Trang nguồn chỉ liệt kê bản tin hiện hành nên tin quá cũ không thể kiểm chứng. Muốn giữ lâu hơn, tăng `VECTOR_DB_TIME_WINDOW_DAYS`.

## Cấu hình

Mọi tham số nằm trong `config.py`: đường dẫn DB, model embedding, `CHUNK_SIZE`/`CHUNK_OVERLAP`/`CHUNK_SEPARATORS`, `VECTOR_DB_SCORE_THRESHOLD`, `VECTOR_DB_TIME_WINDOW_DAYS`, `DEFAULT_URLS` và các tham số LLM (`LLM_MODEL_ID`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`).

## Cấu trúc thư mục

| Thư mục | Vai trò |
|---|---|
| `collection/` | Crawl bài viết từ nguồn chính thống |
| `clean_data/` | Chuẩn hóa và tách từ tiếng Việt |
| `chunking/` | Cắt chunk, gắn metadata thời gian |
| `temporal/` | Nhận diện ngày, khoảng ngày (`find_dates`, `TemporalDetector`) |
| `model_embedding/` | Embedding, ChromaDB, tìm kiếm và lọc ngày |
| `query_parser/` | Phân tích câu hỏi: thời gian, địa điểm, câu truy vấn sạch |
| `LLM_reasoning/` | Prompt, gọi OpenAI API, phân tích JSON |
| `services/` | Điều phối crawl và đồng bộ; bước tìm bằng chứng dùng chung |
| `storage/` | Khởi tạo SQLite, truy vấn, bảng log |
| `evaluation/` | Dữ liệu kiểm thử và script đánh giá |
| `tests/` | Test đơn vị |
| `.claude/` | Quy tắc, agent và skill cho Claude Code (xem `.claude/CLAUDE.md`) |

## Đánh giá

`evaluation/evaluate.py` in Accuracy, Precision/Recall/F1 theo nhãn, Macro-F1 và confusion matrix. Để tái lập, dùng skill `rag-evaluation` (`.claude/skills/rag-evaluation/`): `run_benchmark.py` chạy trên một bản sao ChromaDB và ghi `predictions.csv`, `run_config.json`; `compute_metrics.py` tính metric và so sánh với baseline. Recall@K, Precision@K, MRR cần cột `gold_article_ids` trong benchmark.

## Hạn chế đã biết

- Benchmark hiện có 11 mẫu, quá ít để kết luận thống kê, và gắn với dữ liệu tháng 9/2026: các câu "hôm nay", "trong 6 giờ tới" không có bằng chứng nếu corpus cũ hơn.
- Chưa chạy đánh giá đầy đủ với OpenAI; chưa có số liệu baseline.
- Địa điểm trong câu hỏi được tách ra nhưng không dùng để lọc truy xuất, chỉ xuất hiện trong prompt và câu truy vấn.
- Ngày dạng "23 / 09" (có khoảng trắng quanh dấu `/`) và khoảng tháng như "tháng 10-12/2026" chưa được nhận diện.
- Câu hỏi không ghi năm được coi là năm hiện tại.
- `search_relevant_chunks` quét toàn bộ chunk rồi lọc ngày bằng Python nên chậm dần khi corpus lớn.
