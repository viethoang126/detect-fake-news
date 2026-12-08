import sqlite3
from datetime import datetime
from config import DB_PATH, VECTOR_DB_TIME_WINDOW_DAYS


def insert_article(source, url, main_title, title, content, fetched_at):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            INSERT OR IGNORE INTO raw_official_data
            (source, url, main_title, title, content, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (source, url, main_title, title, content, fetched_at),
        )
        conn.commit()
        return cursor.rowcount == 1
    except sqlite3.IntegrityError:
        print(f"ERROR duplicate url: {url}")
        return False
    finally:
        conn.close()


def delete_old_data(db_path=DB_PATH, days=VECTOR_DB_TIME_WINDOW_DAYS):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    query = """
    DELETE FROM raw_official_data
    WHERE fetched_at < datetime('now', ?, 'localtime')
    """
    cursor.execute(query, (f"-{int(days)} days",))
    conn.commit()
    conn.close()
    print("đã dọn dẹp xong dữ liệu trong data.db")


def log_fact_check(user_query, ai_label, ai_reason, db_path=DB_PATH):
    try:
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                """
                INSERT INTO fact_check_logs (user_query, ai_label, ai_reason, checked_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_query, ai_label, ai_reason, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
        finally:
            conn.close()
        return True
    except sqlite3.Error as e:
        print(f" Không ghi được fact_check_logs: {e}", flush=True)
        return False
