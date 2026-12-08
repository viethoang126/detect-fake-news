"""Test nhận diện ngày (L2, L3): số liệu như 'cấp 3-4' không được coi là ngày.

Chạy từ thư mục gốc:  venv/Scripts/python.exe -X utf8 -B -m unittest tests.test_date_detection -v
Không tải model: stub sentence_transformers/chromadb và tắt NER (underthesea).
"""
import sys
import types
import unittest
from datetime import datetime

sys.dont_write_bytecode = True
sys.modules["underthesea"] = None
for _name in ("sentence_transformers", "chromadb"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["sentence_transformers"].SentenceTransformer = object
sys.modules["chromadb"].PersistentClient = object

from chunking.recursive_chunking import canonical_event_date, chunk_text
from model_embedding.embedding import WeatherVectorDB
from query_parser.query_parser import QueryParser
from temporal.temporal_detector import TemporalDetector, find_dates

PUBLISHED = "2026-12-07 10:00:00"


def exprs(text):
    return [e["text"] for e in TemporalDetector().detect(text)["expressions"]]


class FindDatesTest(unittest.TestCase):
    def test_numeric_ranges_are_not_dates(self):
        for text in ("gió cấp 3-4", "sóng cao 2-3 m", "nhiệt độ 10-12 độ", "mưa 25-28 mm"):
            self.assertEqual(find_dates(text), [], text)

    def test_real_dates_are_kept(self):
        cases = {
            "ngày 5/12 có mưa": (5, 12, None),
            "16/6 nước dâng": (16, 6, None),
            "ngày 5-12 có mưa": (5, 12, None),
            "vào 05-12-2026": (5, 12, 2026),
            "vào 5/12/26": (5, 12, 2026),
            "(5/12)": (5, 12, None),
        }
        for text, (d, m, y) in cases.items():
            found = find_dates(text)
            self.assertEqual(len(found), 1, text)
            self.assertEqual((found[0]["day"], found[0]["month"], found[0]["year"]), (d, m, y), text)

    def test_invalid_dates_rejected(self):
        for text in ("31/2", "32/1", "5/13", "29/2/2026"):
            self.assertEqual(find_dates(text), [], text)
        self.assertEqual(len(find_dates("29/2/2024")), 1)

    def test_dash_between_two_dates_keeps_both(self):
        self.assertEqual([d["text"] for d in find_dates("21/9-23/9")], ["21/9", "23/9"])
        self.assertEqual(len(find_dates("21/9/2025-23/9/2025")), 2)
        self.assertEqual(find_dates("3-4-5"), [])

    def test_decimals_and_iso_not_split(self):
        self.assertEqual(find_dates("nước dâng 0.1/0.2 m"), [])
        self.assertEqual(find_dates("2026-04-03"), [])


class DetectorTest(unittest.TestCase):
    def test_detector_ignores_measurements(self):
        self.assertEqual(exprs("Gió mạnh cấp 3-4, sóng cao 2-3 m, nhiệt độ 10-12 độ."), [])

    def test_detector_keeps_dates_and_ranges(self):
        self.assertEqual(exprs("Từ 21/9 đến 23/9 có mưa"), ["21/9", "23/9"])
        self.assertIn("Ngày 5/12", exprs("Ngày 5/12 trời nắng"))
        self.assertIn("2026-04-03", exprs("cập nhật 2026-04-03"))


class EventDateTest(unittest.TestCase):
    def test_measurement_no_longer_becomes_event_date(self):
        text = ", ".join(exprs("Gió mạnh cấp 3-4, sóng cao 2-3 m."))
        self.assertEqual(canonical_event_date(text, PUBLISHED), "2026-12-07")

    def test_explicit_date_becomes_event_date(self):
        self.assertEqual(canonical_event_date("21/9, 23/9", PUBLISHED), "2026-09-21")
        self.assertEqual(canonical_event_date("ngày 5/12/2025", PUBLISHED), "2025-12-05")


class ParserTest(unittest.TestCase):
    def setUp(self):
        self.parser = QueryParser()

    def test_explicit_date(self):
        start, end, expr = self.parser.extract_time_range("Hà Nội ngày 5/12 có mưa lớn")
        self.assertEqual((start, end, expr), ("2026-12-05", "2026-12-05", "ngày 5/12"))

    def test_measurement_not_parsed_as_date(self):
        for q in ("gió cấp 3-4 trên vịnh bắc bộ", "sóng cao 2-3 m"):
            start, end, expr = self.parser.extract_time_range(q)
            self.assertIsNone(expr, q)
            parsed = self.parser.parse(q)
            self.assertEqual(parsed["cleaned_query"], q)


class RangeParserTest(unittest.TestCase):
    """L1: khoảng 'từ d/m đến d/m' phải giữ đủ ngày kết thúc."""

    def setUp(self):
        self.parser = QueryParser()
        self.year = datetime.now().year

    def test_benchmark_style_range(self):
        q = "từ 21/9 đến 30/9 ven biển bắc bộ giai đoạn triều trung bình có xu hướng tăng đến 22/9 rồi giảm"
        start, end, expr = self.parser.extract_time_range(q)
        self.assertEqual((start, end), (f"{self.year}-09-21", f"{self.year}-09-30"))
        self.assertEqual(expr, "từ 21/9 đến 30/9")

    def test_variants(self):
        y = self.year
        cases = {
            "từ ngày 21/9 đến ngày 23/9 có mưa": (f"{y}-09-21", f"{y}-09-23", "từ ngày 21/9 đến ngày 23/9"),
            "từ 1/10 tới 5/10 gió mạnh": (f"{y}-10-01", f"{y}-10-05", "từ 1/10 tới 5/10"),
            "từ 21/9/2025 đến 23/9/2025": ("2025-09-21", "2025-09-23", "từ 21/9/2025 đến 23/9/2025"),
            "từ 21/9 đến 30/9 năm 2025 mưa": ("2025-09-21", "2025-09-30", "từ 21/9 đến 30/9 năm 2025"),
            "từ 21/9 đến 23/9/2025": ("2025-09-21", "2025-09-23", "từ 21/9 đến 23/9/2025"),
            "từ 28/12 đến 2/1 có rét": (f"{y}-12-28", f"{y + 1}-01-02", "từ 28/12 đến 2/1"),
            "Từ 21/9 đến 30/9 ven biển": (f"{y}-09-21", f"{y}-09-30", "Từ 21/9 đến 30/9"),
        }
        for q, expected in cases.items():
            self.assertEqual(self.parser.extract_time_range(q), expected, q)

    def test_cleaned_query_drops_whole_expression(self):
        parsed = self.parser.parse("Từ 21/9 đến 30/9 ven biển bắc bộ")
        self.assertEqual(parsed["cleaned_query"], "ven biển bắc bộ")
        self.assertEqual(parsed["time_info"]["start_date"], f"{self.year}-09-21")
        self.assertEqual(parsed["time_info"]["end_date"], f"{self.year}-09-30")
        self.assertTrue(parsed["time_info"]["is_range"])

    def test_single_date_and_non_range_unchanged(self):
        y = self.year
        self.assertEqual(self.parser.extract_time_range("ngày 5/12 có mưa")[:2], (f"{y}-12-05",) * 2)
        self.assertEqual(self.parser.extract_time_range("mưa 21/9 đến 23/9")[:2], (f"{y}-09-21",) * 2)
        self.assertEqual(self.parser.extract_time_range("gió cấp 3-4"), (None, None, None))


class FilterTest(unittest.TestCase):
    def match(self, text, day, expr="", end=None, event_date=None):
        metadata = {"temporal_expressions": expr}
        if event_date:
            metadata["event_date"] = event_date
        return WeatherVectorDB._matches_requested_dates(metadata, day, end or day, text)

    def test_range_with_years_is_expanded(self):
        chunk = "từ 21/9/2026 đến 23/9/2026"
        self.assertTrue(self.match(chunk, "2026-09-22"))
        self.assertTrue(self.match(chunk, "2026-09-21"))
        self.assertTrue(self.match(chunk, "2026-09-23"))
        self.assertFalse(self.match(chunk, "2026-09-24"))
        self.assertFalse(self.match(chunk, "2025-09-22"))

    def test_range_with_one_year_and_compact_dash(self):
        self.assertTrue(self.match("từ 21/9 đến 23/9/2026", "2026-09-22"))
        self.assertFalse(self.match("từ 21/9 đến 23/9/2026", "2025-09-22"))
        self.assertTrue(self.match("trong 21/9-23/9", "2026-09-22"))
        self.assertTrue(self.match("trong 21/9/2026-23/9/2026", "2026-09-22"))

    def test_range_without_years_still_ignores_year(self):
        self.assertTrue(self.match("từ 21/9 đến 23/9", "2026-09-22"))
        self.assertFalse(self.match("từ 21/9 đến 23/9", "2026-09-24"))

    def test_range_crossing_year(self):
        self.assertTrue(self.match("từ 28/12 đến 2/1", "2027-01-01"))
        self.assertTrue(self.match("từ 28/12 đến 2/1", "2026-12-30"))
        self.assertTrue(self.match("từ 28/12/2026 đến 2/1/2027", "2027-01-01"))
        self.assertTrue(self.match("từ 28/12 đến 2/1/2027", "2026-12-30"))
        self.assertFalse(self.match("từ 28/12/2026 đến 2/1/2027", "2026-01-01"))

    def test_query_range_overlapping_chunk_range(self):
        self.assertTrue(self.match("từ 21/9/2026 đến 23/9/2026", "2026-09-23", end="2026-09-30"))
        self.assertFalse(self.match("từ 21/9/2026 đến 23/9/2026", "2026-09-24", end="2026-09-30"))

    def test_long_connector_is_not_a_range(self):
        chunk = "nhận định ngày 01/10 : - bắc bộ và bắc trung bộ có mưa từ khoảng ngày 24/9"
        self.assertFalse(self.match(chunk, "2026-09-21"))
        self.assertFalse(self.match(chunk, "2026-12-01"))
        self.assertTrue(self.match(chunk, "2026-09-24"))
        self.assertTrue(self.match(chunk, "2026-10-01"))

    def test_short_filler_in_connector_is_still_a_range(self):
        self.assertTrue(self.match("từ 21/9 đến hết ngày 23/9", "2026-09-22"))
        self.assertTrue(self.match("từ 21/9 đến sáng 23/9", "2026-09-22"))
        self.assertTrue(self.match("từ ngày 11/9 - 10/10/2026", "2026-09-24"))
        self.assertFalse(self.match("từ ngày 11/9 - 10/10/2026", "2026-10-11"))

    def test_tokenized_parentheses_around_first_date(self):
        chunk = "cảnh báo từ đêm nay ( 21/9 ) đến ngày 25/9 , trên các sông có lũ"
        self.assertTrue(self.match(chunk, "2026-09-24"))
        self.assertTrue(self.match(chunk, "2026-09-25"))
        self.assertFalse(self.match(chunk, "2026-09-26"))

    def test_compact_day_range_sharing_month(self):
        chunk = "khu vực vịnh thái lan ( 24 - 28/09 ) khu vực bắc biển đông"
        self.assertTrue(self.match(chunk, "2026-09-26"))
        self.assertTrue(self.match(chunk, "2026-09-24"))
        self.assertFalse(self.match(chunk, "2026-09-23"))
        self.assertFalse(self.match(chunk, "2026-09-29"))
        self.assertTrue(self.match("từ 21–23/9 có mưa", "2026-09-22"))
        self.assertTrue(self.match("từ 24 - 28/09/2026 có mưa", "2026-09-26"))
        self.assertFalse(self.match("từ 24 - 28/09/2026 có mưa", "2025-09-26"))

    def test_compact_range_does_not_swallow_chained_dates(self):
        self.assertFalse(self.match("ngày 21/9 - 23/9", "2026-09-24"))
        self.assertFalse(self.match("cấp 9 - 7/10", "2026-10-08"))

    def test_single_date_year_comparison(self):
        self.assertFalse(self.match("ngày 21/9/2024 có mưa", "2026-09-21"))
        self.assertTrue(self.match("ngày 21/9/2024 có mưa", "2024-09-21"))
        self.assertTrue(self.match("ngày 21/9 có mưa", "2026-09-21"))
        self.assertTrue(self.match("ngày 21/9/24 có mưa", "2024-09-21"))

    def test_event_date_fallback_compares_full_date(self):
        self.assertTrue(self.match("mưa to", "2026-12-07", event_date="2026-12-07"))
        self.assertFalse(self.match("mưa to", "2026-12-07", event_date="2025-12-07"))
        self.assertFalse(self.match("ngày 21/9/2024 có mưa", "2026-09-21", event_date="2024-09-21"))

    def test_measurement_chunk_not_matched_to_date(self):
        self.assertFalse(self.match("gió cấp 3-4", "2026-04-03"))

    def test_real_date_and_range_still_match(self):
        self.assertTrue(self.match("mưa ngày 3/4", "2026-04-03"))
        self.assertTrue(self.match("từ 21/9 đến 23/9", "2026-09-22"))



class ChunkingTest(unittest.TestCase):
    def test_decimals_are_not_split(self):
        text = " ".join(
            f"trạm {i} đo được 96.{i % 10} mm , mực nước dâng 0.{i % 10} đến 0.{(i + 1) % 10} m ."
            for i in range(30)
        )
        chunks = chunk_text(text)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertNotRegex(chunk, r"^\.\d", chunk)
            self.assertNotRegex(chunk, r"\d\.$", chunk)

    def test_sentence_dot_still_splits(self):
        text = ("mưa rào và dông rải rác . " * 30).strip()
        self.assertGreater(len(chunk_text(text)), 1)


class LocationFilterTest(unittest.TestCase):
    def test_locations_do_not_change_chroma_query(self):
        class FakeCollection:
            def __init__(self):
                self.kwargs = None

            def count(self):
                return 3

            def query(self, **kwargs):
                self.kwargs = kwargs
                return {"documents": [["a"]], "metadatas": [[{"event_date": "2026-12-07"}]],
                        "distances": [[0.1]], "ids": [["x"]]}

        db = WeatherVectorDB.__new__(WeatherVectorDB)
        db.collection = FakeCollection()
        db.get_embedding = lambda text: [0.0]
        out = db.search_relevant_chunks("q", target_locations=["đà nẵng"])
        self.assertNotIn("where", db.collection.kwargs)
        self.assertEqual(len(out), 1)


class NoEvidenceTest(unittest.TestCase):
    def test_shared_no_evidence_result(self):
        from services.pipeline import no_evidence_detection, search_evidence

        detection = no_evidence_detection()
        self.assertEqual(detection["label"], "UNCERTAIN")
        for key in ("reason", "source", "score"):
            self.assertIn(key, detection)

        class FakeDB:
            def search_relevant_chunks(self, **kwargs):
                return [{"score": 0.1, "text": "a"}, {"score": 0.9, "text": "b"}]

        parsed = {"cleaned_query": "q", "time_info": {}, "locations": []}
        self.assertEqual([r["text"] for r in search_evidence(FakeDB(), parsed)], ["b"])


class ParseJsonFallbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("transformers", "torch", "numpy"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["transformers"].AutoTokenizer = object
        sys.modules["transformers"].pipeline = object
        from LLM_reasoning.LLM_reasoning import parse_json_safe

        cls.parse = staticmethod(parse_json_safe)

    def label(self, text):
        return self.parse(text, [{"id": "u", "score": 0.5}])["label"]

    def test_valid_json_unchanged(self):
        self.assertEqual(self.label('{"label": "FAKE", "reason": "x", "source_id": "1"}'), "FAKE")

    def test_broken_json_single_label(self):
        self.assertEqual(self.label('{"label": "FAKE", "reason": "x'), "FAKE")
        self.assertEqual(self.label("kết luận: real"), "REAL")

    def test_conflicting_or_missing_labels_are_uncertain(self):
        self.assertEqual(self.label("không phải REAL mà là FAKE"), "UNCERTAIN")
        self.assertEqual(self.label("tin này unreal, không rõ"), "UNCERTAIN")
        self.assertEqual(self.label("không có nhãn"), "UNCERTAIN")
        self.assertEqual(self.label(""), "UNCERTAIN")


class PromptRulesTest(unittest.TestCase):
    def test_prompt_builds_with_uncertain_guidance(self):
        for name in ("transformers", "torch", "numpy"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["transformers"].AutoTokenizer = object
        sys.modules["transformers"].pipeline = object
        from LLM_reasoning.LLM_reasoning import build_reasoning_prompt

        evidence = [{"id": 1, "text": "t", "temporal_expressions": "", "temporal_source": "",
                     "fetched_at": "2026-12-07", "event_date": "", "score": 0.5}]
        prompt = build_reasoning_prompt("câu hỏi", evidence, {"date": "2026-12-07"})
        self.assertIn("câu hỏi", prompt)
        self.assertIn("không evidence nào nhắc đến địa điểm", prompt)
        self.assertIn("chọn UNCERTAIN, không", prompt)
        self.assertIn('"label": "REAL" hoặc "FAKE" hoặc "UNCERTAIN"', prompt)


class LLMClientTest(unittest.TestCase):
    def make_client(self, create):
        from LLM_reasoning.LLM_reasoning import LLMClient

        client = LLMClient.__new__(LLMClient)
        client.model_id = "m"
        completions = types.SimpleNamespace(create=create)
        client.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
        return client

    @staticmethod
    def reply(text):
        message = types.SimpleNamespace(content=text)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    def test_missing_api_key_raises(self):
        import os
        from unittest import mock
        from LLM_reasoning.LLM_reasoning import LLMClient

        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                LLMClient("m")

    def test_generate_sends_system_and_user_roles(self):
        seen = {}

        def create(**kwargs):
            seen.update(kwargs)
            return self.reply('{"label": "REAL"}')

        out = self.make_client(create).generate("sys", "usr")
        self.assertEqual(out, '{"label": "REAL"}')
        self.assertEqual([m["role"] for m in seen["messages"]], ["system", "user"])
        self.assertEqual(seen["response_format"], {"type": "json_object"})

    def test_retries_without_temperature_when_rejected(self):
        from openai import BadRequestError
        import httpx

        calls = []

        def create(**kwargs):
            calls.append("temperature" in kwargs)
            if "temperature" in kwargs:
                request = httpx.Request("POST", "http://x")
                response = httpx.Response(400, request=request)
                raise BadRequestError("Unsupported value: temperature", response=response, body=None)
            return self.reply("{}")

        self.make_client(create).generate("s", "u")
        self.assertEqual(calls, [True, False])

    def test_api_failure_returns_empty_json(self):
        def create(**kwargs):
            raise RuntimeError("network down")

        self.assertEqual(self.make_client(create).generate("s", "u"), "{}")


class RetentionTest(unittest.TestCase):
    def test_raw_data_retention_follows_window_days(self):
        import os
        import sqlite3
        import tempfile
        from datetime import timedelta
        from storage.db import delete_old_data

        path = os.path.join(tempfile.mkdtemp(), "t.db")
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE raw_official_data (url TEXT, fetched_at TEXT)")
        now = datetime.now()
        for name, age in (("d1", 1), ("d5", 5), ("d20", 20)):
            stamp = (now - timedelta(days=age)).strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("INSERT INTO raw_official_data VALUES (?, ?)", (name, stamp))
        conn.commit()
        conn.close()

        delete_old_data(db_path=path, days=7)
        conn = sqlite3.connect(path)
        kept = sorted(r[0] for r in conn.execute("SELECT url FROM raw_official_data"))
        conn.close()
        self.assertEqual(kept, ["d1", "d5"])


class EvaluateNoSyncTest(unittest.TestCase):
    def setUp(self):
        import evaluation.evaluate as ev

        self.ev = ev
        self.synced = []
        self.orig_db = ev.WeatherVectorDB
        self.orig_sync = sys.modules.get("services.sync")
        fake_sync = types.ModuleType("services.sync")
        fake_sync.crawl_and_sync = lambda: (self.synced.append(1) or ("synced-db", 0, 0))
        sys.modules["services.sync"] = fake_sync

        class FakeDB:
            count_value = 3

            def __init__(inner):
                inner.collection = types.SimpleNamespace(count=lambda: FakeDB.count_value)

        self.FakeDB = FakeDB
        ev.WeatherVectorDB = FakeDB

    def tearDown(self):
        self.ev.WeatherVectorDB = self.orig_db
        if self.orig_sync is None:
            sys.modules.pop("services.sync", None)
        else:
            sys.modules["services.sync"] = self.orig_sync

    def test_default_does_not_crawl(self):
        db = self.ev.get_vector_db()
        self.assertIsInstance(db, self.FakeDB)
        self.assertEqual(self.synced, [])

    def test_sync_flag_crawls(self):
        self.assertEqual(self.ev.get_vector_db(sync=True), "synced-db")
        self.assertEqual(self.synced, [1])

    def test_empty_db_exits_with_message(self):
        self.FakeDB.count_value = 0
        with self.assertRaises(SystemExit):
            self.ev.get_vector_db()


class EvaluateMetricsTest(unittest.TestCase):
    def test_report_has_per_label_metrics_and_confusion(self):
        import contextlib
        import io
        import evaluation.evaluate as ev

        rows = [
            {"id": "1", "label": "REAL", "pred": "REAL"},
            {"id": "2", "label": "REAL", "pred": "FAKE"},
            {"id": "3", "label": "FAKE", "pred": "FAKE"},
            {"id": "4", "label": "UNCERTAIN", "pred": "UNCERTAIN"},
        ]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            ev.report_metrics(rows)
        text = buffer.getvalue()
        self.assertIn("Accuracy: 75.0% (3/4)", text)
        self.assertIn("Macro-F1", text)
        self.assertIn("Confusion matrix", text)
        self.assertIn("| REAL | 100.0% | 50.0% |", text)
        self.assertIn("không thể tính Recall@K", text)


class FactCheckLogTest(unittest.TestCase):
    def test_log_row_is_written(self):
        import os
        import sqlite3
        import tempfile
        from storage.db import log_fact_check

        path = os.path.join(tempfile.mkdtemp(), "t.db")
        conn = sqlite3.connect(path)
        conn.execute(
            "CREATE TABLE fact_check_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "user_query TEXT, ai_label TEXT, ai_reason TEXT, checked_at TEXT)"
        )
        conn.commit()
        conn.close()

        self.assertTrue(log_fact_check("câu hỏi", "REAL", "lý do", db_path=path))
        conn = sqlite3.connect(path)
        row = conn.execute("SELECT user_query, ai_label, ai_reason, checked_at FROM fact_check_logs").fetchone()
        conn.close()
        self.assertEqual(row[:3], ("câu hỏi", "REAL", "lý do"))
        self.assertRegex(row[3], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")

    def test_log_failure_does_not_raise(self):
        import os
        import tempfile
        from storage.db import log_fact_check

        path = os.path.join(tempfile.mkdtemp(), "empty.db")
        self.assertFalse(log_fact_check("q", "REAL", "r", db_path=path))


if __name__ == "__main__":
    unittest.main()
