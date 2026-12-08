---
paths:
  - "LLM_reasoning/**"
  - "main.py"
---

# LLM client

- Reasoning gọi OpenAI API (SDK `openai`, `chat.completions`), model cấu hình ở `LLM_MODEL_ID`. Không còn model local.
- Khóa API chỉ đọc từ biến môi trường `OPENAI_API_KEY` (có thể đặt trong `.env`, được `config.py` nạp bằng `load_dotenv()`; `.env` đã nằm trong `.gitignore`); không ghi vào code, config, log hay git. Thiếu khóa thì `LLMClient` raise `RuntimeError`.
- Query và evidence được gửi tới OpenAI; không đưa dữ liệu nhạy cảm vào query.
- `temperature=LLM_TEMPERATURE` (0), `max_completion_tokens=LLM_MAX_TOKENS`, `response_format=json_object`, timeout/retry theo `LLM_TIMEOUT_SECONDS`/`LLM_MAX_RETRIES`. Nếu model từ chối `temperature` thì gọi lại không có tham số này (khi đó kết quả không hoàn toàn xác định).
- Lỗi gọi API được in ra và `generate` trả `"{}"` (nhãn `UNCERTAIN`).
- Đầu ra bắt buộc là JSON `{"label": "REAL|FAKE|UNCERTAIN", "reason": "...", "source_id": "..."}`. `parse_json_safe` phải luôn trả về dict có `label`, `reason`, `source`, `score`, kể cả khi parse lỗi.
- Nếu không load được LLM, `main.py` trả về nhãn `UNCERTAIN` kèm các đoạn evidence thay vì crash.
