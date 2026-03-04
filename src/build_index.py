import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def iter_articles(con: sqlite3.Connection, batch_size: int):
    cur = con.cursor()
    cur.execute(
        'SELECT article_id, doc_id, chapter_id, article_no, article_text '
        'FROM articles ORDER BY article_id'
    )
    while True:
        rows = cur.fetchmany(batch_size)
        if not rows:
            break
        yield rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-index", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--embed-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--sql-batch", type=int, default=200)
    ap.add_argument("--embed-batch", type=int, default=32)
    ap.add_argument("--max-chars", type=int, default=2500)
    args = ap.parse_args()

    Path(args.out_index).parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(args.db)
    t0 = time.time()
    try:
        total = con.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        if total == 0:
            raise SystemExit("No articles in DB.")

        embedder = SentenceTransformer(args.embed_model)

        id_index = None  # faiss.IndexIDMap2
        meta = {}        # keyed by article_id (string)

        done = 0
        dim = None

        for batch in iter_articles(con, args.sql_batch):
            ids = np.array([r[0] for r in batch], dtype=np.int64)
            texts = [(r[4] or "").strip()[: args.max_chars] for r in batch]

            embs_parts = []
            for i in range(0, len(texts), args.embed_batch):
                part = texts[i:i + args.embed_batch]
                e = embedder.encode(part, normalize_embeddings=True)
                embs_parts.append(np.asarray(e, dtype=np.float32))
            embs = np.vstack(embs_parts)

            if id_index is None:
                dim = int(embs.shape[1])
                base = faiss.IndexFlatIP(dim)
                id_index = faiss.IndexIDMap2(base)

            id_index.add_with_ids(embs, ids)

            for article_id, doc_id, chapter_id, article_no, _ in batch:
                meta[str(article_id)] = {
                    "doc_id": doc_id,
                    "chapter_id": chapter_id,
                    "article_no": article_no,
                }

            done += len(batch)
            print(f"Indexed {done}/{total}")

            del texts, embs_parts, embs

        faiss.write_index(id_index, args.out_index)
        with open(args.out_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

        report = {
            "db": args.db,
            "embed_model": args.embed_model,
            "index_type": "IndexIDMap2(IndexFlatIP)",
            "dim": dim,
            "articles_indexed": total,
            "sql_batch": args.sql_batch,
            "embed_batch": args.embed_batch,
            "max_chars": args.max_chars,
            "seconds": round(time.time() - t0, 2),
        }
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"Saved index: {args.out_index}")
        print(f"Saved meta : {args.out_meta}")
        print(f"Report     : {args.report}")

    finally:
        con.close()


if __name__ == "__main__":
    main()