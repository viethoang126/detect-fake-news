import json
import os
import re
from openai import OpenAI, BadRequestError
from config import LLM_MAX_TOKENS, LLM_TEMPERATURE, LLM_TIMEOUT_SECONDS, LLM_MAX_RETRIES


class LLMClient:
    def __init__(self, model_id):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Thiếu biến môi trường OPENAI_API_KEY")
        self.model_id = model_id
        self.client = OpenAI(
            api_key=api_key,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
        )
        print(f" Sẵn sàng gọi OpenAI API với model {model_id}", flush=True)

    def generate(self, system_message: str, user_message: str) -> str:
        params = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            "max_completion_tokens": LLM_MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "temperature": LLM_TEMPERATURE,
        }
        try:
            try:
                response = self.client.chat.completions.create(**params)
            except BadRequestError as e:
                if "temperature" not in str(e).lower():
                    raise
                params.pop("temperature")
                response = self.client.chat.completions.create(**params)
            return response.choices[0].message.content or "{}"
        except Exception as e:
            print(f" Lỗi gọi OpenAI API: {e}", flush=True)
            return "{}"

def build_reasoning_prompt(
            query,
            evidence,
            parsed_query_info=None
        ):
        
        query_date = "N/A"
        query_end_date = "N/A"
        query_date_expr = "N/A"

        if parsed_query_info:
            query_date = parsed_query_info.get(
                "date",
                "N/A"
            )

            query_date_expr = parsed_query_info.get(
                "date_expr",
                "N/A"
            )
            time_info = parsed_query_info.get("time_info", {})
            query_end_date = time_info.get("end_date", query_date)


        context_parts = []

        for item in evidence:

            temporal_expressions = item[
                "temporal_expressions"
            ]

            event_date = item.get("event_date", "")
            fetched_at = item[
                "fetched_at"
            ]

            temporal_source = item[
                "temporal_source"
            ]

            if temporal_expressions:
                temporal_info = (
                    f"Temporal expression: "
                    f"{temporal_expressions}\n"
                    f"Temporal source: content\n"
                    f"Event date metadata: {event_date}"
                )
            else:
                temporal_info = (
                    f"Temporal expression: NONE\n"
                    f"Temporal source: fetched_at fallback\n"
                    f"Fetched at: {fetched_at}"
                )

            context_parts.append(
                f"""
    [EVIDENCE {item["id"]}]
    Content:
    {item["text"]}
    {temporal_info}
    Semantic similarity:
    {item["score"]:.4f}
    """
            )
        context = "\n".join(context_parts)
        return f"""
    Bạn là hệ thống xác minh thông tin thiên tai.

    Hãy xác minh câu hỏi dựa CHỈ trên các evidence chính thống
    được cung cấp.

    [QUERY]

    Câu hỏi gốc:
    {query}

    Ngày được xác định từ query:
    {query_date}

    Ngày kết thúc của query:
    {query_end_date}

    Biểu thức thời gian trong query:
    {query_date_expr}


    [EVIDENCE]

    {context}


    [QUY TẮC QUYẾT ĐỊNH NGHIÊM NGẶT]

    1. Ưu tiên thời gian được biểu diễn trực tiếp trong nội dung
    evidence và Event date metadata.

    2. Nếu evidence ghi một khoảng thời gian, ví dụ "21/9 đến 23/9",
    thì thông tin áp dụng cho mọi ngày trong khoảng đó, bao gồm cả
    ngày bắt đầu và ngày kết thúc. Vì vậy, ngày 22/9 nằm trong khoảng
    21/9 đến 23/9.

    3. Nếu evidence không chứa temporal expression thì chỉ dùng
    fetched_at fallback như ngày tham chiếu gần đúng, không gọi đó là
    thời gian sự kiện chắc chắn.

    4. Không được mặc định rằng fetched_at là thời gian của sự kiện
    nếu evidence đã có temporal expression.

    5. So sánh toàn bộ khoảng thời gian của query với thời gian hoặc
    khoảng thời gian của evidence trước khi kết luận.

    6. Nếu evidence nói về một thời điểm khác với query và không
    có cơ sở để suy ra rằng thông tin áp dụng cho query,
    không được dùng evidence đó để xác nhận query.

    7. Nếu evidence khớp địa điểm, thời gian và hiện tượng được hỏi,
    ưu tiên REAL dù câu chữ evidence không giống hệt query.

    8. Nếu query phát biểu phủ định một hiện tượng thời tiết, nhưng
    evidence cùng thời gian và địa điểm cho thấy hiện tượng đó xảy ra,
    phải chọn FAKE.

    9. Chọn UNCERTAIN khi evidence không đủ thông tin để xác định
    rõ thời gian, địa điểm hoặc sự kiện, hoặc khi các dữ liệu mâu thuẫn
    mà không có căn cứ rõ ràng. Cụ thể, chọn UNCERTAIN khi:
    - không evidence nào nhắc đến địa điểm được hỏi (hoặc vùng chứa
      địa điểm đó);
    - evidence chỉ cùng chủ đề chung mà không nói về hiện tượng,
      mức độ hoặc số liệu được hỏi;
    - evidence không phủ nhận hay xác nhận được điều query nói.

    10. Việc evidence không nhắc tới một hiện tượng KHÔNG chứng minh
    hiện tượng đó không xảy ra; trường hợp đó chọn UNCERTAIN, không
    chọn FAKE. Chỉ chọn FAKE khi evidence cùng thời gian và địa điểm
    nêu thông tin trái với query.

    11. "Semantic similarity" chỉ là điểm tìm kiếm, không phải bằng
    chứng. Điểm cao không có nghĩa evidence xác nhận query.

    12. KHÔNG được trả về UNCERTAIN chỉ vì vẫn muốn "an toàn". Nếu
    evidence đã đủ để khẳng định hoặc bác bỏ, hãy quyết định.


    [OUTPUT]

    Chỉ trả về JSON:

    {{
        "label": "REAL" hoặc "FAKE" hoặc "UNCERTAIN",
        "reason": "giải thích ngắn gọn và trực tiếp",
        "source_id": "ID evidence"
    }}
    """


def parse_json_safe(text, results):
    """Parse JSON từ LLM output - nếu fail thì fallback"""
    text = text.strip()
    match = re.search(r'\{[^{}]*"label"[^{}]*\}', text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if "label" in data and data["label"] in ["REAL", "FAKE", "UNCERTAIN"]:
                source_id = data.get("source_id", "1")
                try:
                    idx = int(source_id) - 1
                except (TypeError, ValueError):
                    idx = 0
                if not 0 <= idx < len(results):
                    idx = 0
                data["source"] = results[idx].get("id", "unknown") if results else "unknown"
                data["score"] = results[idx].get("score", 0) if results else 0
                return data
        except json.JSONDecodeError:
            pass
    
    found = set(re.findall(r"\b(REAL|FAKE|UNCERTAIN)\b", text.upper()))
    label = found.pop() if len(found) == 1 else "UNCERTAIN"
    
    return {
        "label": label,
        "reason": text[:100],
        "source": results[0].get("id", "unknown") if results else "unknown",
        "score": results[0].get("score", 0) if results else 0
    }


def llm_reasoning(llm_client: LLMClient, query: str, results: list, parsed_query_info=None) -> dict:
        evidence = []
        for i, r in enumerate(results, 1):
            evidence.append({
            "id": i,
            "text": r.get("text", ""),
            "temporal_expressions": r.get("metadata", {}).get(
                "temporal_expressions",
                r.get("temporal_expressions", "")
            ),
            "temporal_source": r.get("metadata", {}).get(
                "temporal_source",
                r.get("temporal_source", "")
            ),
            "fetched_at": r.get("metadata", {}).get(
                "fetched_at",
                r.get("fetched_at", "")
            ),
            "event_date": r.get("metadata", {}).get("event_date", ""),
            "score": r.get("score", 0)
        })

        user_prompt = build_reasoning_prompt(
                    query,
                    evidence,
                    parsed_query_info
                )
        system_prompt = (
            "Bạn là chuyên gia phát hiện tin giả thời tiết. "
            "Không được trả về UNCERTAIN khi evidence đã đủ để xác nhận hoặc bác bỏ. "
            "Nếu query phủ định một hiện tượng nhưng evidence cùng thời gian và địa điểm cho thấy hiện tượng đó xảy ra, phải trả về FAKE. "
            "Nếu evidence khớp thời gian, địa điểm và hiện tượng, phải trả về REAL. "
            "Chỉ trả về JSON đúng định dạng: {\"label\":\"REAL|FAKE|UNCERTAIN\",\"reason\":\"...\",\"source_id\":\"...\"}."
        )
        raw_response = llm_client.generate(system_message=system_prompt, user_message=user_prompt)
        return parse_json_safe(raw_response, results)

