from config import VECTOR_DB_SCORE_THRESHOLD

NO_EVIDENCE_REASON = "Không tìm thấy tài liệu đối chứng đủ độ tin cậy."


def search_evidence(vector_db, parsed_query: dict) -> list:
    time_info = parsed_query.get("time_info", {})
    raw_results = vector_db.search_relevant_chunks(
        query_comment=parsed_query["cleaned_query"],
        start_date=time_info.get("start_date"),
        end_date=time_info.get("end_date"),
        target_locations=parsed_query.get("locations", []),
    )
    return [r for r in raw_results if r["score"] >= VECTOR_DB_SCORE_THRESHOLD]


def no_evidence_detection() -> dict:
    return {
        "label": "UNCERTAIN",
        "reason": NO_EVIDENCE_REASON,
        "source": "unknown",
        "score": 0.0,
    }
