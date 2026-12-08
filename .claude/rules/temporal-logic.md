---
paths:
  - "LLM_reasoning/**"
  - "model_embedding/**"
  - "temporal/**"
  - "query_parser/**"
---

# Logic thời gian và quyết định nhãn

Xử lý thời gian là phần cốt lõi của hệ thống.

- Một khoảng thời gian trong evidence (vd "21/9 đến 23/9") áp dụng cho mọi ngày trong khoảng, gồm cả ngày đầu và ngày cuối.
- Evidence không có biểu thức thời gian chỉ dùng `fetched_at` làm mốc gần đúng, không coi đó là thời gian sự kiện chắc chắn. Không dùng `fetched_at` khi evidence đã có biểu thức thời gian.
- Evidence khác thời điểm với query và không có cơ sở suy ra áp dụng cho query thì không dùng để xác nhận query.
- Query phủ định một hiện tượng mà evidence cùng thời gian/địa điểm xác nhận hiện tượng đó → `FAKE`.
- Evidence khớp địa điểm, thời gian, hiện tượng → ưu tiên `REAL`, dù câu chữ không giống hệt.
- Chỉ `UNCERTAIN` khi evidence thiếu thông tin hoặc mâu thuẫn không có căn cứ; không chọn `UNCERTAIN` chỉ để "an toàn".

Các quy tắc này nằm ở hai nơi: prompt trong `LLM_reasoning/LLM_reasoning.py::build_reasoning_prompt` và logic lọc ngày trong `model_embedding/embedding.py` (`_matches_requested_dates`). Sửa một nơi thì phải kiểm tra nơi còn lại.
