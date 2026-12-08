#!/usr/bin/env python
"""Tính metric Retrieval + Classification từ predictions.csv (chỉ dùng thư viện chuẩn).

Cột bắt buộc : id, label (gold), pred
Cột tùy chọn : stage, gold_article_ids ('|' phân tách), retrieved_article_ids ('|' phân tách,
               mỗi phần tử là article_id của 1 chunk theo thứ tự rank, cho phép lặp)

Retrieval được tính ở mức chunk -> article: chunk liên quan nếu article_id của nó nằm trong gold.
  Precision@K = (số chunk liên quan trong top-K) / K
  Recall@K    = (số gold article xuất hiện trong top-K) / (số gold article)
  MRR         = trung bình 1/rank của chunk liên quan đầu tiên (0 nếu không có)
Chỉ query có gold_article_ids khác rỗng mới vào Retrieval; số còn lại được báo cáo riêng.
"""
import argparse
import csv
import json
import sys
from math import comb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LABELS = ["REAL", "FAKE", "UNCERTAIN"]


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def split_ids(value):
    return [x.strip() for x in (value or "").split("|") if x.strip()]


def classification(rows):
    cm = {g: {p: 0 for p in LABELS} for g in LABELS}
    invalid = 0
    for r in rows:
        g, p = r["label"].strip().upper(), r["pred"].strip().upper()
        if g not in LABELS:
            raise ValueError(f"id={r['id']}: nhãn gold không hợp lệ: {g!r}")
        if p not in LABELS:
            invalid += 1
            p = "UNCERTAIN"
        cm[g][p] += 1
    n = len(rows)
    correct = sum(cm[l][l] for l in LABELS)
    per = {}
    for l in LABELS:
        tp = cm[l][l]
        support = sum(cm[l].values())
        predicted = sum(cm[g][l] for g in LABELS)
        prec = tp / predicted if predicted else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[l] = {"precision": prec, "recall": rec, "f1": f1, "support": support, "predicted": predicted}
    present = [l for l in LABELS if per[l]["support"] > 0]
    macro = sum(per[l]["f1"] for l in present) / len(present) if present else 0.0
    return {
        "n": n, "correct": correct, "accuracy": correct / n if n else 0.0,
        "macro_f1": macro, "macro_f1_labels": present,
        "per_label": per, "confusion": cm, "invalid_pred": invalid,
    }


def retrieval(rows, ks):
    ev = [r for r in rows if split_ids(r.get("gold_article_ids"))]
    out = {"n_evaluated": len(ev), "n_skipped_no_gold": len(rows) - len(ev), "ks": {}, "mrr": None}
    if not ev:
        return out
    rr = 0.0
    acc = {k: {"p": 0.0, "r": 0.0} for k in ks}
    for r in ev:
        gold = set(split_ids(r["gold_article_ids"]))
        ranked = split_ids(r.get("retrieved_article_ids"))
        first = next((i for i, a in enumerate(ranked, 1) if a in gold), None)
        rr += 1.0 / first if first else 0.0
        for k in ks:
            top = ranked[:k]
            acc[k]["p"] += sum(1 for a in top if a in gold) / k
            acc[k]["r"] += len(gold & set(top)) / len(gold)
    out["mrr"] = rr / len(ev)
    for k in ks:
        out["ks"][k] = {"precision": acc[k]["p"] / len(ev), "recall": acc[k]["r"] / len(ev)}
    return out


def stage_breakdown(rows):
    if not rows or "stage" not in rows[0]:
        return None
    out = {}
    for r in rows:
        s = r.get("stage") or "unknown"
        d = out.setdefault(s, {"n": 0, "correct": 0})
        d["n"] += 1
        d["correct"] += int(r["label"].strip().upper() == r["pred"].strip().upper())
    return out


def compare(base_rows, new_rows):
    b = {r["id"]: r for r in base_rows}
    n = {r["id"]: r for r in new_rows}
    common = sorted(set(b) & set(n), key=lambda x: (len(x), x))
    only_b, only_n = set(b) - set(n), set(n) - set(b)
    fixed = broken = 0
    for i in common:
        gb = b[i]["label"].strip().upper() == b[i]["pred"].strip().upper()
        gn = n[i]["label"].strip().upper() == n[i]["pred"].strip().upper()
        if not gb and gn:
            fixed += 1
        elif gb and not gn:
            broken += 1
    disc = fixed + broken
    p = min(1.0, 2 * sum(comb(disc, i) for i in range(0, min(fixed, broken) + 1)) / 2 ** disc) if disc else 1.0
    gold_mismatch = [i for i in common if b[i]["label"].strip().upper() != n[i]["label"].strip().upper()]
    return {
        "n_common": len(common), "only_in_baseline": len(only_b), "only_in_new": len(only_n),
        "gold_label_mismatch_ids": gold_mismatch, "fixed": fixed, "broken": broken,
        "mcnemar_exact_p": p,
        "baseline": classification([b[i] for i in common]),
        "new": classification([n[i] for i in common]),
        "baseline_retrieval": None, "new_retrieval": None,
        "_common": common,
    }


def pct(x):
    return f"{x:.1%}"


def print_report(res, title):
    c = res["classification"]
    print(f"## {title}\n")
    print(f"Số mẫu: {c['n']} | Accuracy: {pct(c['accuracy'])} ({c['correct']}/{c['n']}) | "
          f"Macro-F1: {pct(c['macro_f1'])} (trên nhãn có support: {', '.join(c['macro_f1_labels'])})")
    if c["invalid_pred"]:
        print(f"CẢNH BÁO: {c['invalid_pred']} dự đoán không hợp lệ, đã tính là UNCERTAIN.")
    print("\n### Classification theo nhãn\n")
    print("| Nhãn | Precision | Recall | F1 | Support | Số lần dự đoán |\n|---|---|---|---|---|---|")
    for l in LABELS:
        p = c["per_label"][l]
        print(f"| {l} | {pct(p['precision'])} | {pct(p['recall'])} | {pct(p['f1'])} | {p['support']} | {p['predicted']} |")
    print("\n### Confusion matrix (hàng = gold, cột = dự đoán)\n")
    print("| gold \\ pred | " + " | ".join(LABELS) + " |\n|---|" + "---|" * len(LABELS))
    for g in LABELS:
        print(f"| {g} | " + " | ".join(str(c["confusion"][g][p]) for p in LABELS) + " |")
    r = res["retrieval"]
    print("\n### Retrieval\n")
    if r["n_evaluated"] == 0:
        print("CHƯA ĐỦ ĐIỀU KIỆN: không có query nào có cột gold_article_ids, "
              "không thể tính Recall@K, Precision@K, MRR.")
    else:
        print(f"Số query được đánh giá: {r['n_evaluated']} (bỏ qua {r['n_skipped_no_gold']} query không có gold evidence)\n")
        print("| K | Precision@K | Recall@K |\n|---|---|---|")
        for k, v in r["ks"].items():
            print(f"| {k} | {pct(v['precision'])} | {pct(v['recall'])} |")
        print(f"\nMRR: {r['mrr']:.4f}")
    sb = res["stage_breakdown"]
    if sb:
        print("\n### Accuracy theo giai đoạn ra quyết định\n")
        print("| stage | n | đúng | accuracy |\n|---|---|---|---|")
        for s, d in sb.items():
            print(f"| {s} | {d['n']} | {d['correct']} | {pct(d['correct'] / d['n'])} |")
    if c["n"] < 30:
        print(f"\nLƯU Ý: chỉ có {c['n']} mẫu; khoảng tin cậy rất rộng, không kết luận thống kê từ các con số này.")


def evaluate(rows, ks):
    return {"classification": classification(rows), "retrieval": retrieval(rows, ks),
            "stage_breakdown": stage_breakdown(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("--baseline", help="predictions.csv của baseline để so sánh (cùng benchmark)")
    ap.add_argument("--ks", default="1,3,5")
    ap.add_argument("--json", help="ghi toàn bộ kết quả ra file JSON")
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]

    rows = read_rows(a.predictions)
    for need in ("id", "label", "pred"):
        if rows and need not in rows[0]:
            sys.exit(f"Thiếu cột bắt buộc: {need}")
    res = evaluate(rows, ks)
    print_report(res, f"Kết quả: {a.predictions}")
    out = {"run": res}

    if a.baseline:
        brows = read_rows(a.baseline)
        cmp_ = compare(brows, rows)
        common = set(cmp_.pop("_common"))
        cmp_["baseline_full"] = evaluate([r for r in brows if r["id"] in common], ks)
        cmp_["new_full"] = evaluate([r for r in rows if r["id"] in common], ks)
        for k in ("baseline", "new", "baseline_retrieval", "new_retrieval"):
            cmp_.pop(k)
        out["comparison"] = cmp_
        bc, nc = cmp_["baseline_full"]["classification"], cmp_["new_full"]["classification"]
        print("\n## So sánh với baseline (cùng tập id)\n")
        print(f"Số id chung: {cmp_['n_common']} | chỉ có ở baseline: {cmp_['only_in_baseline']} | chỉ có ở lần chạy mới: {cmp_['only_in_new']}")
        if cmp_["gold_label_mismatch_ids"]:
            print(f"CẢNH BÁO: gold label khác nhau giữa 2 lần chạy ở id {cmp_['gold_label_mismatch_ids']} -> so sánh KHÔNG hợp lệ.")
        print("\n| Metric | Baseline | Mới | Δ |\n|---|---|---|---|")
        print(f"| Accuracy | {pct(bc['accuracy'])} | {pct(nc['accuracy'])} | {nc['accuracy'] - bc['accuracy']:+.1%} |")
        print(f"| Macro-F1 | {pct(bc['macro_f1'])} | {pct(nc['macro_f1'])} | {nc['macro_f1'] - bc['macro_f1']:+.1%} |")
        for l in LABELS:
            x, y = bc["per_label"][l]["f1"], nc["per_label"][l]["f1"]
            print(f"| F1 {l} | {pct(x)} | {pct(y)} | {y - x:+.1%} |")
        br, nr = cmp_["baseline_full"]["retrieval"], cmp_["new_full"]["retrieval"]
        if br["mrr"] is not None and nr["mrr"] is not None:
            print(f"| MRR | {br['mrr']:.4f} | {nr['mrr']:.4f} | {nr['mrr'] - br['mrr']:+.4f} |")
            for k in ks:
                for m in ("precision", "recall"):
                    x, y = br["ks"][k][m], nr["ks"][k][m]
                    print(f"| {m.capitalize()}@{k} | {pct(x)} | {pct(y)} | {y - x:+.1%} |")
        print(f"\nSai -> đúng: {cmp_['fixed']} | đúng -> sai: {cmp_['broken']} | "
              f"McNemar exact p = {cmp_['mcnemar_exact_p']:.3f} (p lớn hoặc ít mẫu = chưa đủ bằng chứng là có cải thiện)")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
