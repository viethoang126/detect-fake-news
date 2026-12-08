# Cấu hình

Mọi tham số nằm trong `config.py`: đường dẫn DB, model embedding (`keepitreal/vietnamese-sbert`), `CHUNK_SIZE`/`CHUNK_OVERLAP`, LLM (`LLM_MODEL_ID`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`), `VECTOR_DB_TOP_K`, `VECTOR_DB_SCORE_THRESHOLD`, `VECTOR_DB_TIME_WINDOW_DAYS`, `DEFAULT_URLS`.

- Không hard-code các giá trị này ở nơi khác; import từ `config`.
- Thêm tham số mới vào `config.py`, không rải trong module.
