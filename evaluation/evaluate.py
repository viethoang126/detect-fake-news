import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse
import importlib.util

import pandas as pd

from LLM_reasoning.LLM_reasoning import llm_reasoning, LLMClient
from model_embedding.embedding import WeatherVectorDB
from query_parser.query_parser import QueryParser
from services.pipeline import search_evidence, no_evidence_detection
from config import LLM_MODEL_ID

def predict(query, vector_db, query_parser, llm):

    
    parsed_query = query_parser.parse(query)

    results = search_evidence(vector_db, parsed_query)

    if not results:
        return no_evidence_detection()["label"]

    detection = llm_reasoning(
        llm,
        query,
        results,
        parsed_query_info=parsed_query
    )

    return detection.get("label", "UNCERTAIN")




METRICS_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".claude", "skills", "rag-evaluation", "scripts", "compute_metrics.py",
)


def load_metrics_module():
    spec = importlib.util.spec_from_file_location("compute_metrics", METRICS_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def report_metrics(rows):
    if not os.path.exists(METRICS_SCRIPT):
        correct = sum(1 for r in rows if r["pred"] == r["label"])
        print(f"Accuracy: {correct / len(rows):.2%} ({correct}/{len(rows)})" if rows else "Accuracy: 0.00% (0/0)")
        return
    metrics = load_metrics_module()
    metrics.print_report(metrics.evaluate(rows, ks=[1, 3, 5]), "Kết quả đánh giá evaluation/test.csv")


def get_vector_db(sync=False):
    if sync:
        from services.sync import crawl_and_sync
        print("Đồng bộ dữ liệu (--sync)...")
        vector_db, _, _ = crawl_and_sync()
        return vector_db

    vector_db = WeatherVectorDB()
    if vector_db.collection.count() == 0:
        raise SystemExit("ChromaDB đang trống. Chạy main.py hoặc thêm --sync để nạp dữ liệu trước khi đánh giá.")
    print(f"Dùng corpus hiện có: {vector_db.collection.count()} chunks (không crawl, không xóa dữ liệu).")
    return vector_db


def main(argv=None):
    parser = argparse.ArgumentParser(description="Đánh giá trên evaluation/test.csv")
    parser.add_argument("--sync", action="store_true",
                        help="crawl và đồng bộ dữ liệu trước khi đánh giá (mặc định: dùng corpus hiện có)")
    args = parser.parse_args(argv)

    vector_db = get_vector_db(sync=args.sync)

    print("Khởi tạo Query Parser...")
    query_parser = QueryParser()

    print("Khởi tạo LLM...")
    llm = LLMClient(model_id=LLM_MODEL_ID)

    current_folder = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_folder, "test.csv")
    df = pd.read_csv(csv_path)
    rows = []
    for _, row in df.iterrows():
        prediction = predict(row['query'], vector_db, query_parser, llm)
        rows.append({
            "id": str(row.get("id", len(rows))),
            "label": str(row['label']).strip().upper(),
            "pred": str(prediction).strip().upper(),
        })

    report_metrics(rows)

if __name__ == "__main__":
    main()
