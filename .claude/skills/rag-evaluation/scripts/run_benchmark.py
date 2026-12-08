#!/usr/bin/env python
"""Chạy pipeline hiện có trên benchmark và ghi predictions.csv + run_config.json.

Tái sử dụng nguyên các thành phần của project (QueryParser, WeatherVectorDB, llm_reasoning) và
lặp đúng logic evaluation/evaluate.py::predict, nhưng:
  * KHÔNG gọi crawl_and_sync (hàm đó crawl lại, xóa dữ liệu cũ và làm thay đổi corpus).
  * Ghi lại các chunk truy xuất, stage ra quyết định, và cấu hình/corpus để tái lập.
Không sửa bất kỳ file nguồn nào của pipeline.

Chạy từ thư mục gốc project:
  venv/Scripts/python.exe .claude/skills/rag-evaluation/scripts/run_benchmark.py --out runs/baseline
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.getcwd()
sys.path.insert(0, ROOT)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def article_of(hit):
    meta = hit.get("metadata") or {}
    return meta.get("article_id") or hit["id"].rsplit("_chunk_", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="evaluation/test.csv")
    ap.add_argument("--out", required=True, help="thư mục đầu ra (sẽ được tạo)")
    ap.add_argument("--chroma-path", default=None, help="mặc định: config.CHROMA_DB_PATH (nên trỏ tới bản snapshot)")
    ap.add_argument("--top-k", type=int, default=5, help="5 = giá trị main.py/evaluate.py đang dùng (mặc định của hàm)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true", help="chỉ chạy retrieval (pred để trống, stage=retrieval_only)")
    ap.add_argument("--note", default="", help="ghi chú: thay đổi duy nhất so với baseline")
    a = ap.parse_args()

    import config
    from query_parser.query_parser import QueryParser
    from model_embedding.embedding import WeatherVectorDB
    from LLM_reasoning.LLM_reasoning import llm_reasoning, LLMClient

    with open(a.benchmark, encoding="utf-8-sig", newline="") as f:
        bench = list(csv.DictReader(f))
    if a.limit:
        bench = bench[: a.limit]
    for col in ("id", "query", "label"):
        if bench and col not in bench[0]:
            sys.exit(f"Benchmark thiếu cột {col}")

    os.makedirs(a.out, exist_ok=True)
    chroma_path = a.chroma_path or config.CHROMA_DB_PATH
    vdb = WeatherVectorDB(db_path=chroma_path)
    parser = QueryParser()
    llm = None if a.no_llm else LLMClient(model_id=config.LLM_MODEL_ID)

    all_meta = vdb.collection.get(include=["metadatas"])
    article_ids = sorted({(m or {}).get("article_id", "") for m in all_meta["metadatas"]})
    cfg = {k: getattr(config, k) for k in dir(config) if k.isupper()}
    versions = {}
    for mod in ("openai", "torch", "chromadb", "sentence_transformers"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None
    run_config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": a.note,
        "benchmark": {"path": a.benchmark, "sha256": sha256_file(a.benchmark), "n": len(bench)},
        "git": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty_files": (git("status", "--porcelain") or "").splitlines()},
        "config": cfg,
        "run_args": {"top_k": a.top_k, "chroma_path": chroma_path, "no_llm": a.no_llm},
        "corpus": {"chunks": vdb.collection.count(), "articles": len(article_ids),
                   "article_ids_sha256": hashlib.sha256("\n".join(article_ids).encode()).hexdigest(),
                   "chroma_sqlite_sha256": sha256_file(os.path.join(chroma_path, "chroma.sqlite3"))
                   if os.path.exists(os.path.join(chroma_path, "chroma.sqlite3")) else None},
        "env": {"python": platform.python_version(), "platform": platform.platform(), "packages": versions},
        "llm_decoding": {"do_sample": False, "num_beams": 1},
    }

    fields = ["id", "query", "label", "pred", "stage", "parsed_start", "parsed_end", "parsed_date_expr",
              "parsed_locations", "cleaned_query", "gold_article_ids", "retrieved_article_ids",
              "retrieved_chunk_ids", "retrieved_scores", "kept_n", "reason", "source_chunk_id"]
    rows = []
    for item in bench:
        q = item["query"]
        parsed = parser.parse(q)
        ti = parsed.get("time_info", {})
        raw = vdb.search_relevant_chunks(
            query_comment=parsed["cleaned_query"], top_k=a.top_k,
            start_date=ti.get("start_date"), end_date=ti.get("end_date"),
            target_locations=parsed.get("locations", []),
        )
        kept = [r for r in raw if r["score"] >= config.VECTOR_DB_SCORE_THRESHOLD]
        reason, source, stage = "", "", ""
        if a.no_llm:
            pred, stage = "", "retrieval_only"
        elif not kept:
            pred, stage = "UNCERTAIN", "no_evidence"
        else:
            try:
                det = llm_reasoning(llm, q, kept, parsed_query_info=parsed)
                pred, stage = det.get("label", "UNCERTAIN"), "llm"
                reason, source = det.get("reason", ""), str(det.get("source", ""))
            except Exception as e:
                pred, stage, reason = "UNCERTAIN", "llm_error", repr(e)
        rows.append({
            "id": item["id"], "query": q, "label": item["label"].strip().upper(), "pred": pred, "stage": stage,
            "parsed_start": ti.get("start_date"), "parsed_end": ti.get("end_date"),
            "parsed_date_expr": parsed.get("date_expr"), "parsed_locations": "|".join(parsed.get("locations", [])),
            "cleaned_query": parsed["cleaned_query"], "gold_article_ids": item.get("gold_article_ids", ""),
            "retrieved_article_ids": "|".join(article_of(r) for r in raw),
            "retrieved_chunk_ids": "|".join(r["id"] for r in raw),
            "retrieved_scores": "|".join(str(r["score"]) for r in raw),
            "kept_n": len(kept), "reason": reason, "source_chunk_id": source,
        })
        print(f"[{item['id']}] gold={rows[-1]['label']} pred={pred or '-'} stage={stage} kept={len(kept)}", flush=True)

    with open(os.path.join(a.out, "predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)
    print(f"Đã ghi {a.out}/predictions.csv và run_config.json")


if __name__ == "__main__":
    main()
