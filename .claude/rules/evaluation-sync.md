---
paths:
  - "main.py"
  - "evaluation/**"
---

# Đồng bộ main.py và evaluation

- `evaluation/evaluate.py::predict` lặp lại đúng pipeline của `main.py` (parse → search → lọc theo score → LLM). Mọi thay đổi pipeline ở một bên phải đồng bộ sang bên kia.
- Dữ liệu kiểm thử: `evaluation/test.csv` với các cột `id,query,label`; `label` là `REAL`, `FAKE` hoặc `UNCERTAIN`. Báo cáo gồm Accuracy, Precision/Recall/F1 theo nhãn, Macro-F1, confusion matrix (tính bằng `.claude/skills/rag-evaluation/scripts/compute_metrics.py`); Recall@K/MRR cần thêm cột `gold_article_ids`.
- Chạy từ thư mục gốc project (`python evaluation/evaluate.py`; mặc định dùng corpus hiện có, không crawl; thêm `--sync` để crawl và đồng bộ trước); script tự thêm thư mục gốc vào `sys.path`.
- Chưa có test tự động nào khác ngoài `evaluation/`.
