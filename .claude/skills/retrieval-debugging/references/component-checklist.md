# Checklist theo thành phần (đã đối chiếu với code hiện tại)

| Thành phần | Điểm cần soi | Vị trí code |
|---|---|---|
| Parser thời gian | Ưu tiên: khoảng "từ ... đến ..." → ngày tường minh dd/mm → "trong N ngày tới" → `dateparser` → (trong `parse`) ngày hôm nay. Năm mặc định = năm hiện tại. `dateparser` có thể hiểu sai từ thường | `query_parser/query_parser.py::extract_time_range`, `parse` |
| Parser địa điểm | Ưu tiên `underthesea.ner` (nhãn LOC); nếu rỗng thì danh sách `place_aliases` cố định, rồi regex "tại/ở/vùng ...". Vùng không có trong alias (vd tên biển, đảo) dễ bị bỏ sót | `extract_location_and_entities` |
| Loại thiên tai/thực thể | Không có bước trích riêng; còn lại trong `cleaned_query` và được embed | `parse` |
| Cleaned query | Chỉ bỏ cụm thời gian khớp; giữ nguyên hoa/thường | `parse` |
| Nguồn dữ liệu | `raw_official_data` (SQLite) giữ bài; `delete_old_data` xóa bài `fetched_at` quá 2 ngày; `clear_expired_data` xóa chunk theo `timestamp` quá `VECTOR_DB_TIME_WINDOW_DAYS`. Có thể bài chưa crawl hoặc crawl thiếu nội dung | `storage/db.py`, `embedding.py::clear_expired_data`, `collection/` |
| Chunking | `RecursiveCharacterTextSplitter`, `CHUNK_SIZE=150`, `CHUNK_OVERLAP=30`, separators `\n\n`, `\n`, `.`. Văn bản đã lowercase + `word_tokenize`. Chunk không có ngày thừa kế ngày chunk trước (`temporal_source=inherited`) | `chunking/recursive_chunking.py`, `clean_data/` |
| Metadata | `event_date` = ngày tường minh đầu tiên trong `temporal_expressions` (năm lấy từ `fetched_at` nếu thiếu), hoặc ngày đăng; `location` luôn `""` | `process_and_add_article`, `canonical_event_date` |
| Lọc ngày | So khớp theo (ngày, tháng), **bỏ qua năm**; mở rộng khoảng "a đến b" chỉ khi không có năm; xét cả `temporal_expressions` lẫn text chunk; cuối cùng so `event_date`. Chunk không khớp bị loại hẳn | `embedding.py::_matches_requested_dates` |
| Lọc địa điểm | Chỉ áp dụng nếu tồn tại ít nhất một chunk có `location` khác rỗng; hiện chưa chunk nào có nên không hoạt động | `embedding.py::search_relevant_chunks` |
| Embedding/Similarity | `keepitreal/vietnamese-sbert`, `max_seq_length=256`, vector chuẩn hóa, cosine; `score = 1 - distance`. Truy vấn toàn bộ chunk rồi mới lọc ngày/cắt top-K | `embedding.py` |
| Top-K, ngưỡng, rerank | `top_k` mặc định 5 (`config.VECTOR_DB_TOP_K` không được `main.py` truyền), ngưỡng `VECTOR_DB_SCORE_THRESHOLD=0.35` áp dụng ở `main.py`/`evaluate.py`. Không có reranking | `main.py`, `evaluation/evaluate.py` |

## Thí nghiệm kiểm soát (mỗi thí nghiệm đổi một thứ, trên bản sao)

| Giả thuyết | Thí nghiệm | Kết luận khi |
|---|---|---|
| Lọc ngày loại nhầm | Cấu hình A vs B của script | Gold chỉ xuất hiện ở B |
| Parser sai ngày | Chạy script với query đã sửa đúng cụm thời gian (chỉ đổi cụm đó) | Gold qua lọc sau khi sửa |
| Chunk bị cắt | Lập chỉ mục lại bản sao với `CHUNK_SIZE` khác (chỉ một tham số) | Gold nằm trọn trong một chunk và lên top-K |
| Query/chunk xử lý không nhất quán | Embed query đã lowercase/tokenize giống chunk (chỉ bước đó) | Rank gold cải thiện, các query khác không tệ đi |
| Ngưỡng quá cao | Hạ ngưỡng ở bản sao của lệnh chạy (không sửa config gốc) | Gold vào evidence mà không kéo thêm nhiều chunk sai |
| Top-K quá nhỏ | Tăng `--top-k` | Gold ở rank > 5 vào được top-K |

Sau thí nghiệm luôn chạy lại benchmark (skill `rag-evaluation`) để kiểm tra tác động lên các query khác.
