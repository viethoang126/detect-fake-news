#!/usr/bin/env python
"""Chẩn đoán retrieval cho MỘT query, chỉ đọc, không sửa source pipeline và không ghi dữ liệu.

Tái sử dụng QueryParser và WeatherVectorDB của project. Báo cáo:
  1. Kết quả Query Parser.
  2. Bằng chứng kỳ vọng có trong data.db / ChromaDB không (theo --gold-article hoặc --gold-text).
  3. Metadata của chunk kỳ vọng và việc chúng có qua bộ lọc ngày hiện tại không.
  4. Rank + similarity score của chunk kỳ vọng ở 4 cấu hình, mỗi cấu hình chỉ đổi MỘT bộ lọc:
       A = như pipeline | B = tắt lọc ngày | C = tắt lọc địa điểm | D = tắt cả hai.
  5. Top-K chunk đang được trả về (kèm metadata, score).
Similarity score = 1 - cosine distance; KHÔNG phải xác suất chính xác.

Chạy từ thư mục gốc project, nên trỏ --chroma-path/--db-path tới bản snapshot:
  venv/Scripts/python.exe .claude/skills/retrieval-debugging/scripts/diagnose_retrieval.py \
      --query "..." --gold-article <url> [--gold-text "<đoạn văn bản bằng chứng>"]
"""
import argparse
import json
import os
import sqlite3
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.getcwd())


def norm(s):
    return " ".join((s or "").lower().split())


def short(s, n=110):
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", required=True)
    ap.add_argument("--gold-article", action="append", default=[], help="article_id (URL) chứa bằng chứng; lặp lại được")
    ap.add_argument("--gold-text", action="append", default=[], help="đoạn văn bản bằng chứng (so khớp chuỗi con, bỏ khác biệt hoa/thường và khoảng trắng)")
    ap.add_argument("--chroma-path", default=None)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--top-k", type=int, default=5, help="5 = giá trị main.py thực sự dùng")
    ap.add_argument("--json", help="ghi kết quả có cấu trúc ra file")
    a = ap.parse_args()

    import config
    from query_parser.query_parser import QueryParser
    from model_embedding.embedding import WeatherVectorDB

    chroma_path = a.chroma_path or config.CHROMA_DB_PATH
    db_path = a.db_path or config.DB_PATH
    out = {"query": a.query, "gold_article": a.gold_article, "gold_text": a.gold_text,
           "chroma_path": chroma_path, "db_path": db_path}

    # 1. Query Parser
    parsed = QueryParser().parse(a.query)
    ti = parsed.get("time_info", {})
    start, end = ti.get("start_date"), ti.get("end_date")
    locs = parsed.get("locations", [])
    out["parser"] = parsed
    print("## 1. Query Parser")
    print(f"- original      : {a.query!r}")
    print(f"- cleaned_query : {parsed['cleaned_query']!r}  (đây là chuỗi được embed)")
    print(f"- thời gian     : {start} -> {end} | biểu thức khớp: {ti.get('raw_expression')!r}")
    if not ti.get("raw_expression"):
        print("  CHÚ Ý: không khớp biểu thức thời gian nào; parser có thể đã dùng ngày hôm nay hoặc kết quả dateparser.")
    print(f"- địa điểm      : {locs}")

    # 2. Nguồn dữ liệu
    print("\n## 2. Nguồn dữ liệu")
    gold_texts = [norm(t) for t in a.gold_text]
    sql_hits = []
    if os.path.exists(db_path):
        con = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)
        rows = con.execute("SELECT url, main_title, title, content, fetched_at FROM raw_official_data").fetchall()
        con.close()
        print(f"- data.db: {len(rows)} bài")
        for url, mt, t, content, fetched in rows:
            ok_url = url in a.gold_article
            ok_text = any(g and g in norm(content) for g in gold_texts)
            if ok_url or ok_text:
                sql_hits.append({"url": url, "title": t or mt, "fetched_at": fetched, "content_len": len(content),
                                 "match": "url" if ok_url else "text"})
        for h in sql_hits:
            print(f"  + có trong SQLite ({h['match']}): {h['url']} | fetched_at={h['fetched_at']} | {h['content_len']} ký tự")
        if (a.gold_article or a.gold_text) and not sql_hits:
            print("  - Bằng chứng kỳ vọng KHÔNG có trong data.db (bài chưa crawl, đã bị xóa quá 2 ngày, hoặc gold sai).")
    else:
        print(f"- không thấy {db_path}")
    out["sqlite_hits"] = sql_hits

    vdb = WeatherVectorDB(db_path=chroma_path)
    total = vdb.collection.count()
    allc = vdb.collection.get(include=["documents", "metadatas"])
    id2 = {i: (d, m or {}) for i, d, m in zip(allc["ids"], allc["documents"], allc["metadatas"])}
    gold_ids = [i for i, (d, m) in id2.items()
                if m.get("article_id") in a.gold_article or any(g and g in norm(d) for g in gold_texts)]
    out["chroma_total_chunks"] = total
    out["gold_chunk_ids"] = gold_ids
    n_loc = sum(1 for _, m in id2.values() if m.get("location"))
    print(f"- ChromaDB: {total} chunk; chunk có metadata location khác rỗng: {n_loc}")
    if locs and n_loc == 0:
        print("  CHÚ Ý: không chunk nào có location -> bộ lọc địa điểm KHÔNG được áp dụng (indexed_locations=False).")
    if (a.gold_article or a.gold_text) and not gold_ids:
        print("  - Không có chunk nào của bằng chứng kỳ vọng trong ChromaDB (chưa lập chỉ mục hoặc bị clear_expired_data).")

    # 3. Chunking + metadata của chunk kỳ vọng
    print("\n## 3. Chunk kỳ vọng và metadata")
    chunk_info = []
    for cid in sorted(gold_ids, key=lambda x: (id2[x][1].get("article_id", ""), id2[x][1].get("chunk_id", 0))):
        d, m = id2[cid]
        passes = vdb._matches_requested_dates(m, start, end, d)
        chunk_info.append({"id": cid, "metadata": m, "text": d, "passes_date_filter": passes})
        print(f"- {cid}\n  event_date={m.get('event_date')} | temporal_expressions={m.get('temporal_expressions')!r} | "
              f"temporal_source={m.get('temporal_source')} | location={m.get('location')!r} | fetched_at={m.get('fetched_at')}\n"
              f"  qua lọc ngày hiện tại: {passes}\n  text: {short(d, 220)}")
    out["gold_chunks"] = chunk_info
    for g in gold_texts:
        covering = [i for i in gold_ids if g in norm(id2[i][0])]
        if g and gold_ids and not covering:
            print(f"  CHÚ Ý: đoạn --gold-text không nằm trọn trong một chunk nào (có thể bị cắt giữa hai chunk).")

    # 4. So sánh bật/tắt bộ lọc, mỗi lần đổi một bộ lọc
    print("\n## 4. Rank và similarity score của chunk kỳ vọng (K đầy đủ = toàn bộ chunk còn lại sau lọc)")
    configs = {
        "A (như pipeline)":       dict(start_date=start, end_date=end, target_locations=locs),
        "B (tắt lọc ngày)":       dict(start_date=None, end_date=None, target_locations=locs),
        "C (tắt lọc địa điểm)":   dict(start_date=start, end_date=end, target_locations=None),
        "D (tắt cả hai)":         dict(start_date=None, end_date=None, target_locations=None),
    }
    out["configs"] = {}
    for name, kw in configs.items():
        full = vdb.search_relevant_chunks(query_comment=parsed["cleaned_query"], top_k=max(total, 1), **kw)
        ranks = {r["id"]: (i, r["score"]) for i, r in enumerate(full, 1)}
        thr = config.VECTOR_DB_SCORE_THRESHOLD
        print(f"\n### {name}: còn {len(full)}/{total} chunk sau lọc")
        gold_rows = []
        for cid in gold_ids:
            if cid in ranks:
                rk, sc = ranks[cid]
                note = f"rank {rk}/{len(full)}, score {sc:.4f}, " + ("trong top-%d" % a.top_k if rk <= a.top_k else f"NGOÀI top-{a.top_k}") + \
                       (", >= ngưỡng" if sc >= thr else f", DƯỚI ngưỡng {thr}")
            else:
                note = "bị LOẠI bởi bộ lọc"
            gold_rows.append({"id": cid, "result": note, "rank": ranks.get(cid, (None, None))[0],
                              "score": ranks.get(cid, (None, None))[1]})
            print(f"- gold {cid}: {note}")
        top = full[: a.top_k]
        print(f"- top-{a.top_k}:")
        for i, r in enumerate(top, 1):
            m = r["metadata"]
            mark = "★gold" if r["id"] in gold_ids else "     "
            print(f"  {i}. {mark} score={r['score']:.4f} event_date={m.get('event_date')} "
                  f"expr={m.get('temporal_expressions')!r} | {r['id'][-60:]} | {short(r['text'], 70)}")
        out["configs"][name] = {"remaining": len(full), "gold": gold_rows,
                                "top": [{"id": r["id"], "score": r["score"], "metadata": r["metadata"], "text": r["text"]} for r in top]}

    # 5. Nhất quán embedding
    print("\n## 5. Nhất quán xử lý văn bản trước khi embed")
    sample = next(iter(gold_ids), None) or (allc["ids"][0] if allc["ids"] else None)
    q = parsed["cleaned_query"]
    print(f"- query embed  : {short(q, 150)!r} | có chữ hoa: {q != q.lower()} | max_seq_length={vdb.embedding_model.max_seq_length}")
    if sample:
        d = id2[sample][0]
        print(f"- chunk mẫu    : {short(d, 150)!r} | có chữ hoa: {d != d.lower()} | độ dài {len(d)} ký tự")
        print("- Chunk được lowercase + word_tokenize (underthesea) lúc ingest; query chỉ được cắt cụm thời gian. "
              "Chỉ coi là nguyên nhân nếu có thực nghiệm kiểm soát (Bước 5 trong SKILL.md).")
    print("- Pipeline hiện KHÔNG có reranking; top-K lấy trực tiếp theo similarity sau khi lọc.")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
