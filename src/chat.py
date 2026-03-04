import argparse
import json
import os
import sqlite3

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from google import genai


def fetch_article(con, article_id: int):
    cur = con.execute(
        'SELECT a.article_id, a.article_no, a.article_title, a.article_text, '
        'c.chapter_title '
        'FROM articles a '
        'LEFT JOIN chapters c ON a.chapter_id = c.chapter_id '
        'WHERE a.article_id = ?',
        (article_id,),
    )
    row = cur.fetchone()
    if not row:
        return None
    return {
        "article_id": row[0],
        "article_no": row[1],
        "article_title": row[2],
        "article_text": row[3],
        "chapter_title": row[4],
    }


def make_prompt(question: str, contexts):
    ctx = []
    for i, c in enumerate(contexts, 1):
        cite = f"{c.get('chapter_title') or ''} — المادة {c['article_no']}".strip(" —")
        ctx.append(f"[{i}] ({cite})\n{c['article_text']}")
    ctx_text = "\n\n".join(ctx)

    return f"""أنت مساعد قانوني خاص بمدونة السير المغربية.
أجب اعتماداً على السياق فقط. إذا لم تجد الجواب في السياق قل: "لا أعلم من النص المقدم."

السياق:
{ctx_text}

السؤال: {question}
الجواب (مختصر مع ذكر المواد إن أمكن):"""


def call_gemini(model: str, prompt: str) -> str:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(model=model, contents=prompt)
    return (resp.text or "").strip()

def keyword_search(con: sqlite3.Connection, query: str, k: int = 5):
    # FTS query: try phrase and plain tokens
    q = query.strip()
    if not q:
        return []

    # Phrase match helps for Arabic legal phrases
    phrase = f'"{q}"'
    cur = con.execute("""
        SELECT article_id, bm25(articles_fts) AS rank
        FROM articles_fts
        WHERE articles_fts MATCH ?
        ORDER BY rank
        LIMIT ?;
    """, (phrase, k))

    rows = cur.fetchall()

    # Fallback: token match if phrase returns nothing
    if not rows:
        cur = con.execute("""
            SELECT article_id, bm25(articles_fts) AS rank
            FROM articles_fts
            WHERE articles_fts MATCH ?
            ORDER BY rank
            LIMIT ?;
        """, (q, k))
        rows = cur.fetchall()

    # return article_ids (lower bm25 is better)
    return [int(r[0]) for r in rows]


def retrieve_hybrid(
    con: sqlite3.Connection,
    embedder: SentenceTransformer,
    index,
    query: str,
    topk_vec: int = 5,
    topk_kw: int = 5,
):
    # 1) Keyword search (FTS) - strong for exact Arabic phrases
    kw_ids = keyword_search(con, query, k=topk_kw)

    # 2) Vector search (FAISS)
    q_emb = embedder.encode([query], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype=np.float32)
    scores, vec_ids = index.search(q_emb, topk_vec)

    vec = []
    vec_scores = {}
    for score, aid in zip(scores[0], vec_ids[0]):
        aid = int(aid)
        if aid == -1:
            continue
        vec.append(aid)
        vec_scores[aid] = float(score)

    # 3) Merge (keyword first), dedupe
    merged = []
    seen = set()

    for aid in kw_ids:
        if aid not in seen:
            merged.append(("KW", aid, None))
            seen.add(aid)

    for aid in vec:
        if aid not in seen:
            merged.append(("VEC", aid, vec_scores.get(aid)))
            seen.add(aid)

    # limit output
    return merged[: max(topk_vec, topk_kw)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--embed-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--gemini-model", default="models/gemini-2.5-flash")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--topk-kw", type=int, default=5)
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    try:
        index = faiss.read_index(args.index)
        with open(args.meta, "r", encoding="utf-8") as f:
            _meta = json.load(f)  # not required for hybrid, but kept

        embedder = SentenceTransformer(args.embed_model)

        print("Type a question (or 'exit').\n")
        while True:
            q = input("> ").strip()
            q = q.replace("أ","ا").replace("إ","ا").replace("آ","ا")
            if not q or q.lower() in {"exit", "quit"}:
                break

            hits = retrieve_hybrid(
                con=con,
                embedder=embedder,
                index=index,
                query=q,
                topk_vec=args.topk,
                topk_kw=args.topk_kw,
            )

            contexts = []

            print("\n--- Retrieved (HYBRID) ---")
            for rank, (src, article_id, score) in enumerate(hits, 1):
                a = fetch_article(con, int(article_id))
                if not a:
                    continue
                contexts.append(a)

                if src == "KW":
                    print(f"[{rank}] src=KW  article_id={article_id} المادة={a['article_no']}")
                else:
                    print(f"[{rank}] src=VEC score={score:.3f} article_id={article_id} المادة={a['article_no']}")

            print("--------------------------\n")

            if not contexts:
                print("لا أعلم من النص المقدم. (لا توجد مواد مسترجعة)\n")
                continue

            prompt = make_prompt(q, contexts)
            ans = call_gemini(args.gemini_model, prompt)
            print(ans + "\n")

    finally:
        con.close()

if __name__ == "__main__":
    main()