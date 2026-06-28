import os
import json
import sqlite3
from typing import List, Optional, Dict, Any, Tuple

# Load .env file manually if it exists to avoid dependency on python-dotenv
if os.path.exists(".env"):
    with open(".env", "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                    val = val[1:-1]
                elif val.startswith('p"') and val.endswith('"'):
                    val = val[2:-1]
                elif val.startswith("p'") and val.endswith("'"):
                    val = val[2:-1]
                os.environ[key] = val

import numpy as np
import faiss
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from google import genai

# ----------------------------
# Config
# ----------------------------
DB_PATH = os.getenv("DB_PATH", "artifacts/traffic_law.db")
INDEX_PATH = os.getenv("INDEX_PATH", "artifacts/law.index")
META_PATH = os.getenv("META_PATH", "artifacts/law_meta.json")

EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")

TOPK_VEC = int(os.getenv("TOPK_VEC", "5"))
TOPK_KW = int(os.getenv("TOPK_KW", "5"))

app = FastAPI(title="Morocco Traffic Law RAG API")

# ----------------------------
# Models
# ----------------------------
class AskRequest(BaseModel):
    question: str
    topk_vec: Optional[int] = None
    topk_kw: Optional[int] = None

class Citation(BaseModel):
    article_id: int
    article_no: str
    chapter_title: Optional[str] = None
    score: Optional[float] = None
    source: str  # "KW" or "VEC"

class AskResponse(BaseModel):
    question: str
    answer: str
    citations: List[Citation]

# ----------------------------
# Load resources once (startup)
# ----------------------------
con: sqlite3.Connection = None  # type: ignore
index = None
embedder = None

def fetch_article(con: sqlite3.Connection, article_id: int) -> Optional[Dict[str, Any]]:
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
        "article_id": int(row[0]),
        "article_no": str(row[1]),
        "article_title": row[2],
        "article_text": row[3],
        "chapter_title": row[4],
    }

def keyword_search(con: sqlite3.Connection, query: str, k: int = 5) -> List[int]:
    q = (query or "").strip()
    if not q:
        return []

    phrase = f'"{q}"'
    try:
        cur = con.execute(
            """
            SELECT article_id, bm25(articles_fts) AS rank
            FROM articles_fts
            WHERE articles_fts MATCH ?
            ORDER BY rank
            LIMIT ?;
            """,
            (phrase, k),
        )
        rows = cur.fetchall()

        if not rows:
            cur = con.execute(
                """
                SELECT article_id, bm25(articles_fts) AS rank
                FROM articles_fts
                WHERE articles_fts MATCH ?
                ORDER BY rank
                LIMIT ?;
                """,
                (q, k),
            )
            rows = cur.fetchall()

        return [int(r[0]) for r in rows]
    except sqlite3.OperationalError:
        # FTS table missing
        return []

def retrieve_hybrid(
    con: sqlite3.Connection,
    embedder: SentenceTransformer,
    index,
    query: str,
    topk_vec: int = 5,
    topk_kw: int = 5,
) -> List[Tuple[str, int, Optional[float]]]:
    # Keyword first (exact phrases win)
    kw_ids = keyword_search(con, query, k=topk_kw)

    q_emb = embedder.encode([query], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype=np.float32)
    scores, vec_ids = index.search(q_emb, topk_vec)

    vec_scores: Dict[int, float] = {}
    vec_list: List[int] = []
    for score, aid in zip(scores[0], vec_ids[0]):
        aid = int(aid)
        if aid == -1:
            continue
        vec_list.append(aid)
        vec_scores[aid] = float(score)

    merged: List[Tuple[str, int, Optional[float]]] = []
    seen = set()

    for aid in kw_ids:
        if aid not in seen:
            merged.append(("KW", aid, None))
            seen.add(aid)

    for aid in vec_list:
        if aid not in seen:
            merged.append(("VEC", aid, vec_scores.get(aid)))
            seen.add(aid)

    return merged[: max(topk_vec, topk_kw)]

def make_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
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

def call_gemini(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return (resp.text or "").strip()

@app.on_event("startup")
def startup():
    global con, index, embedder
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    index = faiss.read_index(INDEX_PATH)
    embedder = SentenceTransformer(EMBED_MODEL)

    # meta is optional here; load only to validate file exists
    if not os.path.exists(META_PATH):
        raise RuntimeError(f"Missing meta file: {META_PATH}")
    with open(META_PATH, "r", encoding="utf-8") as f:
        json.load(f)

@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs", "ask": "/ask"}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    q = (req.question or "").strip()
    if len(q) < 3:
        raise HTTPException(status_code=400, detail="Question too short")

    topk_vec = req.topk_vec or TOPK_VEC
    topk_kw = req.topk_kw or TOPK_KW

    hits = retrieve_hybrid(con, embedder, index, q, topk_vec=topk_vec, topk_kw=topk_kw)

    contexts: List[Dict[str, Any]] = []
    citations: List[Citation] = []

    for src, article_id, score in hits:
        a = fetch_article(con, int(article_id))
        if not a:
            continue
        contexts.append(a)
        citations.append(
            Citation(
                article_id=a["article_id"],
                article_no=a["article_no"],
                chapter_title=a.get("chapter_title"),
                score=score,
                source=src,
            )
        )

    if not contexts:
        return AskResponse(question=q, answer="لا أعلم من النص المقدم.", citations=[])

    prompt = make_prompt(q, contexts)
    try:
        answer = call_gemini(prompt)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini API error: {str(e)}. Please check if your GEMINI_API_KEY in .env is valid."
        )

    return AskResponse(question=q, answer=answer, citations=citations)