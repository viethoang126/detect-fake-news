---
paths:
  - "services/**"
  - "collection/**"
  - "storage/**"
  - "clean_data/**"
  - "chunking/**"
  - "temporal/**"
  - "model_embedding/**"
---

# Pipeline ingest

`services/sync.py::crawl_and_sync` chạy khi khởi động `main.py`:

`collection/crawl_official_data.py` crawl `DEFAULT_URLS` → `storage/` lưu bài vào SQLite (`data.db`) → `clean_data/` chuẩn hóa/tách từ (underthesea) → `chunking/recursive_chunking.py` cắt chunk → `temporal/temporal_detector.py` gắn biểu thức thời gian → `model_embedding/embedding.py::WeatherVectorDB` embed và lưu vào ChromaDB (`chroma_db/`).

- Nguồn dữ liệu chỉ là trang chính thống (nchmf.gov.vn); không thêm nguồn không chính thống.
- `data.db` và `chroma_db/` là dữ liệu sinh ra, có thể tạo lại bằng cách chạy `main.py`.
