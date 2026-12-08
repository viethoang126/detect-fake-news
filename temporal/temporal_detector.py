import calendar
import re
from typing import Dict, List


_DATE_RE = re.compile(
    r"(?<![\w./])(?:(?P<prefix>ngày)\s+)?\(?"
    r"(?P<day>\d{1,2})(?P<sep>[/-])(?P<month>\d{1,2})"
    r"(?:(?P=sep)(?P<year>\d{4}|\d{2}))?"
    r"(?!\d|/\d|\.\d)\)?",
    re.IGNORECASE,
)


def find_dates(text: str) -> List[Dict]:
    """Tìm ngày dạng d/m, d/m/y, d-m-yyyy, 'ngày d-m' trong văn bản.

    Dạng d-m không có chữ 'ngày' và không có năm 4 chữ số bị loại, vì thường là
    khoảng số liệu (vd 'gió cấp 3-4', 'sóng cao 2-3 m'). Ngày/tháng phải hợp lệ.
    """
    results = []
    for match in _DATE_RE.finditer(text or ""):
        day = int(match.group("day"))
        month = int(match.group("month"))
        year_text = match.group("year")
        if match.group("sep") == "-" and re.match(r"-\d", text[match.end():]):
            continue
        if match.group("sep") == "-" and not (
            match.group("prefix") or (year_text and len(year_text) == 4)
        ):
            continue
        year = None
        if year_text:
            year = int(year_text) + (2000 if len(year_text) == 2 else 0)
        if not 1 <= month <= 12:
            continue
        if not 1 <= day <= calendar.monthrange(year or 2000, month)[1]:
            continue
        results.append({
            "text": match.group(0).strip(),
            "start": match.start(),
            "end": match.end(),
            "day": day,
            "month": month,
            "year": year,
        })
    return results


class TemporalDetector:

    def __init__(self):
        self.patterns = [
            r"\b\d{4}-\d{1,2}-\d{1,2}\b",
            r"\b\d{1,2}\s+tháng\s+\d{1,2}\b",
            r"\btháng\s+\d{1,2}\b",
            r"\bnăm\s+\d{4}\b",
            r"\bngày\s+\d{1,2}\b",
            r"\b\d+\s+(?:giờ|ngày|tuần|tháng|năm)\b",            
            r"\b\d+\s+"
            r"(?:giờ|ngày|tuần|tháng|năm)"
            r"\s+"
            r"(?:tới|đến|qua|trước|sau)\b",
        ]

        self.compiled_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.patterns
        ]

    def detect(self, text: str) -> Dict:
        if not text or not text.strip():
            return {
                "has_temporal": False,
                "expressions": []
            }

        expressions = []
        for pattern in self.compiled_patterns:
            for match in pattern.finditer(text):
                expression = match.group(0).strip()
                expressions.append({
                    "text": expression,
                    "start": match.start(),
                    "end": match.end()
                })
        for date in find_dates(text):
            expressions.append({
                "text": date["text"],
                "start": date["start"],
                "end": date["end"],
            })

        expressions = self._remove_duplicates(expressions)
        expressions = self._remove_overlaps(expressions)
        expressions.sort(key=lambda x: x["start"])

        return {
            "has_temporal": len(expressions) > 0,
            "expressions": expressions
        }

    @staticmethod
    def _remove_duplicates(expressions: List[Dict]) -> List[Dict]:
        seen = set()
        result = []
        for item in expressions:
            key = (item["start"], item["end"])
            if key not in seen:
                seen.add(key)
                result.append(item)
        return result

    @staticmethod
    def _remove_overlaps(expressions: List[Dict]) -> List[Dict]:
        if not expressions:
            return []

        candidates = sorted(expressions,key=lambda x: (-(x["end"] - x["start"]),x["start"]))
        selected = []
        for candidate in candidates:
            overlap = False
            for existing in selected:
                if (
                    candidate["start"] < existing["end"]
                    and candidate["end"] > existing["start"]
                ):
                    overlap = True
                    break
            if not overlap:
                selected.append(candidate)
        return selected

