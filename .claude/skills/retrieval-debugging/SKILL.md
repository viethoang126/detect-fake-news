---
name: retrieval-debugging
description: Tìm nguyên nhân gốc khiến RAG phát hiện tin giả thời tiết của project này không truy xuất được bằng chứng phù hợp, truy xuất sai tài liệu hoặc xếp hạng sai. Dùng khi một query có evidence mà hệ thống không tìm thấy, ra "không tìm thấy tài liệu đối chứng", chunk đúng bị xếp thấp, hoặc cần phân biệt lỗi retrieval (parser, nguồn dữ liệu, chunking, metadata filter, embedding/ranking) với lỗi suy luận của LLM.
---

# Chẩn đoán lỗi retrieval

Mục tiêu: chỉ ra **thành phần đầu tiên** làm mất hoặc hạ bằng chứng đúng, dựa trên dữ liệu thật, rồi mới đề xuất sửa.

Công cụ chỉ đọc: `${CLAUDE_SKILL_DIR}/scripts/diagnose_retrieval.py` (chạy từ thư mục gốc project bằng `venv/Scripts/python.exe`). Chi tiết điểm cần soi theo từng thành phần: [references/component-checklist.md](references/component-checklist.md).

## Ràng buộc bắt buộc

- Không sửa code khi chưa xác định nguyên nhân hoặc chưa có giả thuyết có căn cứ. Chỉ sửa source khi người dùng cho phép rõ ràng; mặc định chỉ chẩn đoán và đề xuất.
- Không mặc định embedding model là nguyên nhân. Chỉ kết luận sau khi các thành phần đứng trước (parser, nguồn, chunking, filter) đã được loại trừ.
- Không nhầm lỗi retrieval với lỗi LLM: bằng chứng đúng phải nằm trong tập evidence thực sự đưa vào LLM (sau lọc, top-K và `VECTOR_DB_SCORE_THRESHOLD`) thì mới xét LLM.
- Không coi việc thiếu bằng chứng là bằng chứng xác nhận tin giả. "Không tìm thấy" chỉ nói về hệ thống truy xuất, không nói về sự thật của claim.
- Similarity score chỉ để xếp hạng/so sánh, không phải xác suất tài liệu đúng.
- Mỗi thực nghiệm chỉ đổi **một** thành phần.
- Không tạo dữ liệu, log hay metric giả; mọi số liệu lấy từ output thật.
- Không hard-code giải pháp cho một query cụ thể; mọi sửa đổi phải tổng quát và kiểm tra trên các query khác.
- Không ghi vào `data.db`/`chroma_db/` gốc; làm việc trên bản sao (snapshot). Không chạy `crawl_and_sync`/`main.py` để "thử", vì chúng crawl lại và xóa dữ liệu cũ.

## Quy trình

### 1. Tiếp nhận ca lỗi
Ghi lại: query nguyên văn, nhãn mong đợi, **bằng chứng kỳ vọng** (URL bài = `article_id` trong ChromaDB, và đoạn văn bản chứng minh). Thiếu bằng chứng kỳ vọng thì hỏi người dùng hoặc đọc nguồn chính thống để xác định; không lấy chunk hệ thống trả về làm "gold". Nếu không xác định được thì nói rõ, và chỉ chẩn đoán được ở mức hành vi hệ thống.

### 2. Chạy chẩn đoán trên snapshot
Sao chép `data.db` và `chroma_db/` sang thư mục tạm, rồi:
```bash
venv/Scripts/python.exe .claude/skills/retrieval-debugging/scripts/diagnose_retrieval.py \
  --query "<query>" --gold-article "<url>" --gold-text "<đoạn bằng chứng>" \
  --chroma-path <snapshot>/chroma_db --db-path <snapshot>/data.db --json <snapshot>/diag.json
```
Lần đầu sẽ load embedding model. Script in 5 phần tương ứng các bước 3–7 dưới đây. Không chạy được thì báo cáo là chưa chẩn đoán được, không suy đoán.

### 3. Query Parser (phần 1 của output)
Đối chiếu `time_info`, `locations`, `cleaned_query` với ý của query. Lưu ý đã xác minh trong code: khi không khớp biểu thức nào parser dùng kết quả `dateparser` hoặc ngày hôm nay; năm mặc định là năm hiện tại; `cleaned_query` chỉ bỏ cụm thời gian, không lowercase. Loại thiên tai/thực thể không được trích riêng, chúng nằm lại trong `cleaned_query`. Nếu parse sai thì dừng ở đây: đó là nguyên nhân cần kiểm chứng (Bước 8).

### 4. Nguồn dữ liệu (phần 2)
Bằng chứng kỳ vọng có trong `data.db`? Đủ nội dung (so độ dài với trang gốc)? Có chunk trong ChromaDB? Corpus chỉ giữ khoảng 2 ngày nên bài cũ có thể đã bị xóa: khi đó nguyên nhân là **thiếu dữ liệu nguồn**, không phải thuật toán. Đối chiếu với trang gốc nchmf.gov.vn nếu cần; không kết luận "nguồn không có" khi chưa kiểm tra trang gốc.

### 5. Chunking (phần 3)
Bằng chứng nằm trọn trong một chunk? Chunk có đồng thời thời gian, địa điểm, hiện tượng? `temporal_source` là `content`, `inherited` hay `published_time`? Chunk thừa kế ngữ cảnh thời gian từ chunk trước có thể gán sai ngày. Cảnh báo "--gold-text không nằm trọn trong một chunk" nghĩa là bằng chứng bị cắt.

### 6. Metadata filtering (phần 3–4)
- Metadata có đúng (`event_date`, `temporal_expressions`, `location`)?
- Chunk kỳ vọng có qua `_matches_requested_dates` không? So sánh cấu hình A với B (tắt lọc ngày). Gold xuất hiện ở B mà mất ở A → lọc ngày loại nhầm.
- Chunk không có `location` khác rỗng thì lọc địa điểm không hoạt động (đã xác minh: `process_and_add_article` luôn ghi `location=""`). So A với C để xác nhận; đừng giả định lọc địa điểm đang có tác dụng.

### 7. Embedding, similarity, Top-K (phần 4–5)
Chỉ xét khi gold qua được lọc. Đọc rank và score của gold ở cấu hình A và D: gold rank > K (mặc định 5), hoặc score < `VECTOR_DB_SCORE_THRESHOLD` (0.35)? So score chunk liên quan và không liên quan; nếu chênh lệch nhỏ thì ranking kém phân biệt. Kiểm tra tính nhất quán xử lý văn bản query/chunk (chunk lowercase + tokenize lúc ingest, query thì không) nhưng chỉ coi là nguyên nhân khi có thực nghiệm kiểm soát. Pipeline hiện **không có reranking**; ghi rõ là không áp dụng. `main.py` truyền `top_k` mặc định 5 (không dùng `config.VECTOR_DB_TOP_K`).

### 8. Kết luận nguyên nhân
Chọn thành phần đầu tiên theo thứ tự: parser → nguồn dữ liệu → chunking → metadata/filter → embedding/ranking/top-K/ngưỡng. Mỗi kết luận phải dẫn chứng từ output (chunk id, metadata, rank, score, cấu hình A–D). Không đủ bằng chứng thì ghi "giả thuyết chưa xác nhận" kèm thí nghiệm cần làm. Nhiều nguyên nhân thì liệt kê, xếp theo tác động.

### 9. Đề xuất sửa nhỏ nhất và kiểm chứng
- Đề xuất thay đổi tối thiểu, tổng quát, ở đúng một thành phần, và nêu rủi ro lên query khác.
- Chưa có phép của người dùng thì **không sửa**; chỉ trình bày kèm cách kiểm chứng.
- Khi được phép: làm trên nhánh/bản sao, sửa một thứ, chạy lại bước 2 trên cùng snapshot, rồi chạy lại **cả benchmark** (skill `rag-evaluation`, cùng snapshot) để kiểm tra các query khác không bị tệ đi. Với thay đổi chunking/embedding phải lập chỉ mục lại trên bản sao. Nêu số ca tốt lên/xấu đi; ít mẫu thì nói chưa đủ kết luận. Không tuyên bố đã sửa khi chưa có kết quả trước/sau.
- Ghi nhớ quy tắc `.claude/rules/temporal-logic.md`: logic ngày nằm ở cả prompt và `_matches_requested_dates`; sửa một nơi phải kiểm tra nơi còn lại.

## Đầu ra

1. Truy vấn gặp lỗi
2. Bằng chứng kỳ vọng
3. Kết quả Query Parser
4. Danh sách chunk được truy xuất
5. Metadata và similarity score
6. Kết quả kiểm tra từng thành phần (parser, nguồn, chunking, filter, embedding/ranking, top-K/rerank)
7. Nguyên nhân gốc hoặc giả thuyết chưa xác nhận
8. Bằng chứng chứng minh nguyên nhân
9. Phương án khắc phục
10. Kết quả thực nghiệm trước/sau (nếu đã làm)
11. Vấn đề còn tồn tại
