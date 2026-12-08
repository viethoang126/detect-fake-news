import calendar
import sqlite3
import re
from sentence_transformers import SentenceTransformer
import os
import chromadb
from datetime import datetime, timedelta
from config import (
    DB_PATH,
    CHROMA_DB_PATH,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_COLLECTION_NAME,
    VECTOR_DB_TIME_WINDOW_DAYS,
    EMBEDDING_MAX_LENGTH,
)
from temporal.temporal_detector import find_dates

# Từ nối hai ngày thành một khoảng: "đến", "tới" hoặc dấu gạch, kèm tối đa hai từ
# đệm ("đến hết", "đến sáng"). Đoạn nối dài hơn không phải khoảng ngày.
_RANGE_CONNECTOR = re.compile(r"[)\]]?\s*(?:đến|tới|[-–—])(?:\s+[^\W\d_]+){0,2}\s*\(?")

# Khoảng ngày chung tháng viết gọn: "24 - 28/09", "21–23/9/2026".
_COMPACT_RANGE = re.compile(
    r"(?<![\w./])(\d{1,2})\s*[-–—]\s*(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?(?![\d/]|\.\d)"
)


def load_data(db_path=DB_PATH):

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            url,
            content,
            fetched_at
        FROM raw_official_data
    """)

    rows = cursor.fetchall()

    conn.close()

    urls = [row[0] for row in rows]
    texts = [row[1] for row in rows]
    fetched_times = [row[2] for row in rows]

    return urls, texts, fetched_times

class WeatherVectorDB:
    def __init__(self, db_path=CHROMA_DB_PATH, model_name=EMBEDDING_MODEL_NAME):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name=EMBEDDING_COLLECTION_NAME,
            metadata={'hnsw:space': 'cosine'}
        )
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_model.max_seq_length = EMBEDDING_MAX_LENGTH
        print(f"Đã tải mô hình {model_name} thành công")
        print(f"Cơ sở dữ liệu đang chạy tại {os.path.abspath(db_path)} \n")

    def get_embedding(self, text: str):
        return self.embedding_model.encode(text, normalize_embeddings=True).tolist()

    @staticmethod
    def _date_parts(value: str):
        return [
            (date["day"], date["month"], date["year"])
            for date in find_dates(value)
        ]

    @classmethod
    def _date_ranges(cls, value: str):
        """Expand Vietnamese date ranges such as 21/9 đến 23/9."""
        ranges = []
        matches = find_dates(value)
        for first, second in zip(matches, matches[1:]):
            connector = value[first["end"]:second["start"]].strip().lower()
            if not _RANGE_CONNECTOR.fullmatch(connector):
                continue
            ranges.append((
                first["day"], first["month"], first["year"],
                second["day"], second["month"], second["year"],
            ))
        for match in _COMPACT_RANGE.finditer(value or ""):
            first_day, last_day, month = (int(match.group(i)) for i in (1, 2, 3))
            year_text = match.group(4)
            year = int(year_text) + (2000 if year_text and len(year_text) == 2 else 0) if year_text else None
            if not 1 <= month <= 12:
                continue
            if not 1 <= first_day <= last_day <= calendar.monthrange(year or 2000, month)[1]:
                continue
            ranges.append((first_day, month, year, last_day, month, year))
        return ranges

    @staticmethod
    def _range_overlaps(range_value, start, end):
        """Khoảng ngày của chunk có giao với khoảng ngày của query không.

        Khoảng có năm thì so theo ngày đầy đủ; thiếu năm thì thử các năm quanh
        khoảng query (năm trước, năm đầu, năm cuối) và cho phép vắt qua năm.
        """
        start_day, start_month, start_year, end_day, end_month, end_year = range_value
        if start_year is None and end_year is None:
            years = [(year, year) for year in {start.year - 1, start.year, end.year}]
        elif end_year is None:
            years = [(start_year, start_year)]
        elif start_year is None:
            years = [(end_year, end_year)]
        else:
            years = [(start_year, end_year)]

        for first_year, second_year in years:
            try:
                range_start = datetime(first_year, start_month, start_day)
                range_end = datetime(second_year, end_month, end_day)
                if range_end < range_start:
                    if end_year is None:
                        range_end = range_end.replace(year=range_end.year + 1)
                    elif start_year is None:
                        range_start = range_start.replace(year=range_start.year - 1)
                    else:
                        continue
            except ValueError:
                continue
            if range_start <= end and range_end >= start:
                return True
        return False

    @classmethod
    def _matches_requested_dates(cls, metadata, start_date, end_date, text=""):
        """Match a query against every date in a chunk, not only event_date."""
        if not start_date or not end_date:
            return True

        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        if start > end:
            start, end = end, start

        requested_days = [
            start + timedelta(days=offset)
            for offset in range((end - start).days + 1)
        ]
        requested_day_month = {(day.day, day.month) for day in requested_days}
        requested_full = {(day.year, day.month, day.day) for day in requested_days}
        metadata_dates = cls._date_parts(
            metadata.get("temporal_expressions", "")
        )
        metadata_dates.extend(cls._date_parts(text))

        for range_text in (
            metadata.get("temporal_expressions", ""),
            text,
        ):
            for range_value in cls._date_ranges(range_text):
                if cls._range_overlaps(range_value, start, end):
                    return True

        for day, month, year in metadata_dates:
            if year is None:
                if (day, month) in requested_day_month:
                    return True
            elif (year, month, day) in requested_full:
                return True

        event_date = metadata.get("event_date")
        if event_date:
            try:
                event = datetime.strptime(str(event_date), "%Y-%m-%d")
                return (event.year, event.month, event.day) in requested_full
            except ValueError:
                pass
        return False
    
    def add_article(self, article_id: str, text_chunks: list, metadatas: list):
        if not text_chunks:
            return
        
        ids = [f"{article_id}_chunk_{i}" for i in range(len(text_chunks))]
        embeddings = [self.get_embedding(chunk) for chunk in text_chunks]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=text_chunks,
            metadatas=metadatas
        )
        print(f"Đã lưu thành công {len(text_chunks)} chunks cho bài viết {article_id}")

    def search_relevant_chunks(
        self, 
        query_comment: str, 
        top_k: int = 5, 
        start_date: str = None, 
        end_date: str = None, 
        target_locations: list = None,
        target_date: str = None
    ) -> list:
        
        if target_date and not start_date and not end_date:
            start_date = target_date
            end_date = target_date

        query_vector = self.get_embedding(query_comment)
        query_args = {
            "query_embeddings": [query_vector],
            "n_results": max(top_k, self.collection.count()),
        }

        response = self.collection.query(**query_args)

        results = []
        if response and response['documents'] and response['documents'][0]:
            for i in range(len(response['documents'][0])):
                metadata = response['metadatas'][0][i]
                if not self._matches_requested_dates(
                    metadata,
                    start_date,
                    end_date,
                    response['documents'][0][i],
                ):
                    continue
                similarity_score = 1 - response['distances'][0][i]
                results.append({
                    "id": response['ids'][0][i],
                    "text": response['documents'][0][i],
                    "score": round(similarity_score, 4),
                    "metadata": metadata
                })
        results.sort(key=lambda item: item["score"], reverse=True)
        results = results[:top_k]
        return results

    def clear_expired_data(self):
        print("🧹 [HỆ THỐNG DỌN DẸP] Đang quét dữ liệu hết hạn...")
        forty_eight_hours_ago = int(datetime.now().timestamp()) - (VECTOR_DB_TIME_WINDOW_DAYS * 24 * 3600)
        self.collection.delete(
            where={"timestamp": {"$lt": forty_eight_hours_ago}}
        )
