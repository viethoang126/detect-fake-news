---
paths:
  - "main.py"
  - "query_parser/**"
  - "model_embedding/**"
  - "LLM_reasoning/**"
---

# Pipeline xử lý câu hỏi

`main.py` xử lý mỗi câu hỏi qua 4 bước:

1. `query_parser/query_parser.py::QueryParser.parse` → `time_info` (start_date/end_date), `date_expr`, `locations`, `cleaned_query`.
2. `WeatherVectorDB.search_relevant_chunks` tìm theo `cleaned_query`, lọc theo ngày và địa điểm; bỏ kết quả có `score < VECTOR_DB_SCORE_THRESHOLD`.
3. Khởi tạo `LLMClient` lười (lazy): lần hỏi đầu tiên mới tạo client OpenAI (cần `OPENAI_API_KEY`).
4. `LLM_reasoning/LLM_reasoning.py::llm_reasoning` dựng prompt (query + evidence + thông tin thời gian), gọi LLM, `parse_json_safe` trích JSON `{label, reason, source_id}`; nếu parse lỗi thì fallback chỉ nhận nhãn khi đúng một nhãn xuất hiện, nếu không thì UNCERTAIN.
