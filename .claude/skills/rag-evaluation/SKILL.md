---
name: rag-evaluation
description: Đánh giá toàn diện hệ thống RAG phát hiện tin giả thời tiết của project này và xác định lỗi nằm ở retrieval (truy xuất bằng chứng) hay ở LLM (suy luận/phân loại REAL, FAKE, UNCERTAIN). Dùng khi người dùng muốn đánh giá, benchmark, đo accuracy/F1/Recall@K/MRR, phân tích confusion matrix, tìm nguyên nhân dự đoán sai, hoặc kiểm tra một cải tiến có thực sự tốt hơn baseline hay không.
---

# Đánh giá RAG: retrieval hay LLM sai?

Công cụ nằm trong `${CLAUDE_SKILL_DIR}/scripts/` (chạy từ **thư mục gốc project**, dùng `venv/Scripts/python.exe`):
- `run_benchmark.py`: chạy pipeline hiện có trên benchmark, ghi `predictions.csv` và `run_config.json`.
- `compute_metrics.py`: tính metric và so sánh baseline từ `predictions.csv`.

Chi tiết nguyên nhân gốc và mẫu báo cáo: [references/analysis-guide.md](references/analysis-guide.md).

## Ràng buộc bắt buộc

- Không bịa số liệu: mọi con số trong báo cáo phải đến từ output thật của script. Không chạy được thì nói rõ không chạy được.
- Không sửa ground truth để cải thiện metric. Nghi ngờ nhãn sai thì chỉ báo cáo, để người dùng quyết định.
- Không đánh giá retrieval bằng Accuracy của classification. Retrieval chỉ tính bằng Recall@K, Precision@K, MRR trên gold evidence.
- Benchmark chưa có cột `gold_article_ids` thì báo "chưa đủ điều kiện tính metric Retrieval", không tự suy ra gold từ kết quả hệ thống.
- Mỗi lần thử cải tiến chỉ đổi **một** thành phần so với baseline.
- Không tuyên bố cải thiện khi chưa có kết quả thực nghiệm cùng điều kiện; với ít mẫu thì nêu rõ không đủ kết luận.
- Không sửa source pipeline trong quá trình đánh giá; chỉ đề xuất. Chỉ sửa khi người dùng yêu cầu riêng.
- Ưu tiên tái sử dụng code của project; không dùng `evaluation/evaluate.py` để lấy số liệu cuối (xem Bước 3).

## Quy trình

### Bước 1. Kiểm tra benchmark
Đọc `evaluation/test.csv` (cột `id,query,label`, mã hóa `utf-8-sig`). Kiểm tra và báo cáo:
- `id` duy nhất, không có query hoặc label rỗng, không có query trùng lặp (kể cả khác nhau chỉ ở khoảng trắng/hoa thường).
- Nhãn chỉ thuộc `REAL`, `FAKE`, `UNCERTAIN`.
- Phân bố nhãn và tổng số mẫu. Số mẫu nhỏ (< 30) hoặc lệch nhãn nặng thì ghi rõ metric không có ý nghĩa thống kê, nhãn không có mẫu thì F1 của nhãn đó không đo được.
- Cột `gold_article_ids` (URL bài báo gold, phân tách bằng `|`; trùng với `article_id` trong ChromaDB) có hay không. Thiếu thì Bước 5a không thực hiện được.
- Query có biểu thức thời gian tuyệt đối hay không: `QueryParser.parse` mặc định dùng **ngày hôm nay** khi không tìm thấy ngày, nên kết quả có thể đổi theo ngày chạy.
- Nhãn mơ hồ cần người kiểm tra (vd nhãn UNCERTAIN không có tiêu chí rõ).

### Bước 2. Xác định baseline và đóng băng corpus
Ghi lại cấu hình hiện tại từ `config.py` (model embedding, `CHUNK_SIZE`, `CHUNK_OVERLAP`, LLM, `LLM_TEMPERATURE`, `VECTOR_DB_SCORE_THRESHOLD`, `VECTOR_DB_TIME_WINDOW_DAYS`) và git commit. `run_config.json` ghi tự động phần này.

Điểm dễ làm hỏng khả năng tái lập (đã xác minh trong code):
- `crawl_and_sync()` crawl lại web, xóa dữ liệu quá 2 ngày và `clear_expired_data` xóa chunk hết hạn. Corpus thay đổi mỗi lần chạy `main.py` hoặc `evaluate.py`, và benchmark ngày cũ có thể không còn nguồn.
- `main.py` gọi `search_relevant_chunks` không truyền `top_k` nên dùng mặc định 5; `config.VECTOR_DB_TOP_K` không được dùng.
- Trước khi đánh giá, sao chép `data.db` và `chroma_db/` sang một thư mục snapshot (ví dụ `runs/snapshot-<ngày>/`) và đánh giá trên bản sao, truyền qua `--chroma-path`. Không bao giờ ghi đè corpus gốc.

### Bước 3. Chạy pipeline
```bash
venv/Scripts/python.exe .claude/skills/rag-evaluation/scripts/run_benchmark.py \
  --benchmark evaluation/test.csv --out runs/baseline --chroma-path runs/snapshot-<ngày>/chroma_db
```
Script không gọi `crawl_and_sync`, lặp đúng logic `predict` (kể cả `no_evidence` → `UNCERTAIN`), và ghi các chunk top-K thô trước ngưỡng score. Dùng `--no-llm` để chạy riêng retrieval (nhanh, không cần load LLM). Chạy lần đầu cần tải/load LLM nên có thể chậm; chạy xong phải kiểm tra file `predictions.csv` có đủ số dòng bằng benchmark.

### Bước 4–5. Tính metric
```bash
venv/Scripts/python.exe .claude/skills/rag-evaluation/scripts/compute_metrics.py runs/baseline/predictions.csv --json runs/baseline/metrics.json
```
Script in: Accuracy, Precision/Recall/F1 từng nhãn, Macro-F1 (trung bình trên nhãn có support trong gold), Confusion Matrix, Recall@K/Precision@K/MRR (chỉ khi có gold evidence), và accuracy theo `stage` (`no_evidence` = retrieval/filter không trả gì, `llm` = LLM quyết định). Định nghĩa công thức ở đầu file script.

### Bước 6. Phân tích từng ca sai
Với **mỗi** dòng `label != pred`, xem `parsed_*`, `retrieved_*`, `kept_n`, `reason`, rồi đọc chunk thực trong ChromaDB/SQLite. Gán đúng một nguyên nhân gốc theo [analysis-guide](references/analysis-guide.md) (thiếu dữ liệu nguồn, sai trích xuất thời gian/địa điểm, sai chunking, sai metadata filtering, sai retrieval/ranking, LLM sai dù đủ bằng chứng, ground truth sai/mơ hồ). Mỗi kết luận phải dẫn bằng chứng cụ thể (id query, chunk id, điểm score). Không đoán nguyên nhân khi chưa mở chunk.

Quy tắc phân biệt retrieval và LLM: có gold evidence và gold nằm trong top-K mà LLM vẫn sai → lỗi LLM/prompt; gold không nằm trong top-K → lỗi retrieval (chọn tiếp filter, ranking hay chunking); không có gold → ghi "không xác định được", không đoán.

### Bước 7. So sánh baseline
Sau khi thử **một** thay đổi, chạy lại với cùng benchmark, cùng snapshot, `--note "<thay đổi duy nhất>"`, rồi:
```bash
venv/Scripts/python.exe .claude/skills/rag-evaluation/scripts/compute_metrics.py runs/exp1/predictions.csv --baseline runs/baseline/predictions.csv
```
Kiểm tra `run_config.json` hai bên: chỉ khác đúng thay đổi dự định (cùng benchmark sha256, cùng `corpus.article_ids_sha256`, cùng model). Nếu thay đổi chunking/embedding thì phải build lại chỉ mục trên **bản sao** chroma_db và ghi rõ vì corpus chunk đã khác. Báo "cải thiện" chỉ khi số liệu tăng và nêu số ca sai→đúng/đúng→sai cùng p-value McNemar; mẫu nhỏ thì nói rõ là chưa đủ kết luận.

### Bước 8. Đề xuất cải tiến
Xếp theo mức ưu tiên, mỗi đề xuất gắn với số liệu hoặc ca lỗi cụ thể ở Bước 4–6, kèm giả thuyết kiểm chứng và metric dùng để kiểm chứng. Không đề xuất thứ không có bằng chứng từ lần chạy này.

## Đầu ra

Báo cáo gồm đủ các mục, theo mẫu trong analysis-guide:
1. Cấu hình thực nghiệm
2. Bảng metric Retrieval (hoặc lý do chưa đủ điều kiện)
3. Bảng metric Classification
4. Confusion Matrix
5. Phân tích lỗi theo từng thành phần
6. So sánh với baseline (nếu có)
7. Đề xuất cải tiến theo ưu tiên
8. Hạn chế và các vấn đề chưa kiểm chứng
