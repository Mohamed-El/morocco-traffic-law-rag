import argparse
import json
import sqlite3

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


QUERIES = [
    "ما هي شروط رخصة السياقة؟",
    "ما هي السرعة القانونية داخل المدينة؟",
    "ما هي عقوبة عدم وضع حزام السلامة؟",
    "متى يتم سحب رخصة السياقة؟",
    "ما هي قواعد أسبقية المرور في المدارات؟",
]


def fetch_article(con, article_id: int):
    cur = con.execute(
        'SELECT article_id, article_no, article_title FROM articles WHERE article_id = ?',
        (article_id,),
    )
    row = cur.fetchone()
    if not row:
        return None
    return {"article_id": row[0], "article_no": row[1], "article_title": row[2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    index = faiss.read_index(args.index)
    embedder = SentenceTransformer(args.embed_model)

    results = []
    for q in QUERIES:
        q_emb = embedder.encode([q], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype=np.float32)

        scores, ids = index.search(q_emb, args.topk)
        hits = []
        for score, article_id in zip(scores[0], ids[0]):
            if article_id == -1:
                continue
            a = fetch_article(con, int(article_id))
            if a:
                hits.append({**a, "score": float(score)})
        results.append({"query": q, "hits": hits})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    con.close()
    print(f"Saved smoke test results: {args.out}")


if __name__ == "__main__":
    main()