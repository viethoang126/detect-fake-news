# Hướng dẫn phân tích lỗi và mẫu báo cáo

## Cột benchmark mở rộng

`evaluation/test.csv` hiện có `id,query,label`. Để đo retrieval cần thêm:
- `gold_article_ids`: URL bài báo chứa bằng chứng đúng, phân tách bằng `|` (khớp metadata `article_id`, chính là URL). Gán nhãn tay bởi người, trước khi xem kết quả hệ thống. Query nhãn `UNCERTAIN` thường không có gold evidence và bị loại khỏi metric retrieval.
- Gán gold theo article (ổn định giữa các lần chunk lại), không theo chunk id (`<url>_chunk_<i>` đổi khi đổi chunking).

## Phân loại nguyên nhân gốc

Mỗi ca sai gán **một** nguyên nhân chính, ghi thêm nguyên nhân phụ nếu có.

| Nguyên nhân | Dấu hiệu kiểm tra | Nơi xem |
|---|---|---|
| Thiếu dữ liệu nguồn | Không bài nào trong SQLite/ChromaDB nói về ngày/địa điểm/hiện tượng của query (kể cả tìm tay). Corpus chỉ giữ ~2 ngày | `data.db`, `article_ids` trong `run_config.json` |
| Sai trích xuất thời gian/địa điểm | `parsed_start/end`, `parsed_locations` khác với ý của query (vd không bắt được "21/9 đến 30/9", rơi về ngày hôm nay, địa danh thiếu/thừa) | `query_parser/`, `temporal/` |
| Sai chunking | Bằng chứng đúng bị cắt đôi giữa hai chunk, hoặc chunk quá dài/ngắn nên mất ngữ cảnh ngày/địa điểm | `chunking/`, `CHUNK_SIZE`, `CHUNK_OVERLAP` |
| Sai metadata filtering | Gold article bị loại bởi bộ lọc ngày (`_matches_requested_dates`) hoặc địa điểm (`$contains`), thử chạy lại không filter thì gold xuất hiện | `model_embedding/embedding.py` |
| Sai retrieval/ranking | Gold qua được filter nhưng rank thấp hơn K hoặc score dưới `VECTOR_DB_SCORE_THRESHOLD` | `retrieved_scores`, embedding model |
| LLM sai dù đủ bằng chứng | Gold nằm trong `kept` mà nhãn vẫn sai (hiểu sai khoảng thời gian, phủ định, đơn vị, số liệu) | `reason`, `build_reasoning_prompt` |
| Ground truth sai/mơ hồ | Đọc bằng chứng gốc thì nhãn gold không chắc chắn hoặc mâu thuẫn | bài báo gốc; chỉ báo cáo, không sửa nhãn |

Quy tắc loại trừ theo thứ tự: dữ liệu có tồn tại? → thời gian/địa điểm parse đúng? → gold qua filter? → gold vào top-K và qua ngưỡng? → LLM đọc đúng? Dừng ở bước đầu tiên bị fail.

Lưu ý riêng của project: `stage=no_evidence` luôn ra `UNCERTAIN`. Nếu gold là REAL/FAKE thì lỗi nằm ở retrieval/filter/ngưỡng, không phải LLM. Ngược lại gold `UNCERTAIN` mà `stage=no_evidence` có thể đúng "do may mắn": phân biệt với trường hợp LLM thật sự đánh giá.

## Mẫu báo cáo

```
# Báo cáo đánh giá RAG – <ngày>
## 1. Cấu hình thực nghiệm
commit, branch, dirty files | benchmark (n, sha256, phân bố nhãn) | snapshot corpus (số chunk, số article, hash)
model embedding, LLM, decoding, CHUNK_SIZE/OVERLAP, top_k, score threshold, time window
## 2. Retrieval        (bảng K / Precision@K / Recall@K, MRR; hoặc "chưa đủ điều kiện: thiếu gold_article_ids")
## 3. Classification   (Accuracy, Macro-F1, bảng P/R/F1 theo nhãn)
## 4. Confusion Matrix (+ nhận xét hướng nhầm lẫn chính)
## 5. Phân tích lỗi    (bảng: id | gold→pred | nguyên nhân | bằng chứng) + tổng hợp theo thành phần
## 6. So sánh baseline (chỉ khi cùng điều kiện; Δ, số ca đổi, McNemar p)
## 7. Đề xuất          (P0/P1/P2, gắn với số liệu và cách kiểm chứng)
## 8. Hạn chế          (cỡ mẫu, gold thiếu, phụ thuộc ngày chạy, chưa kiểm chứng gì)
```
