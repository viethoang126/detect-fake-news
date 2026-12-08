# CLAUDE.md

## Tổng quan

Hệ thống phát hiện tin giả về **thời tiết/thủy văn/khí hậu (tiếng Việt)**. Với một câu hỏi/tuyên bố của người dùng, hệ thống truy xuất bằng chứng từ dữ liệu chính thống (nchmf.gov.vn) rồi dùng LLM kết luận `REAL`, `FAKE` hoặc `UNCERTAIN`. Kiến trúc RAG, truy xuất chạy local (SQLite + ChromaDB + HuggingFace embedding), bước reasoning gọi OpenAI API (cần biến môi trường `OPENAI_API_KEY`).

## Lệnh thường dùng

Cài đặt: `pip install -r requirement.txt` (môi trường ảo ở `venv/`).

```bash
python main.py                      # đồng bộ dữ liệu, rồi vòng lặp hỏi đáp CLI (gõ 'exit' để thoát)
python evaluation/evaluate.py       # đánh giá trên evaluation/test.csv
python evaluation/create_evaluation_dataset.py   # tạo dữ liệu kiểm thử
```

Các quy tắc chi tiết nằm trong `.claude/rules/`.
