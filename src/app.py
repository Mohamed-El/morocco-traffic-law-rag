import os
import requests
import sqlite3
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DB_PATH = os.getenv("DB_PATH", "artifacts/traffic_law.db")
INDEX_PATH = os.getenv("INDEX_PATH", "artifacts/law.index")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# Page configuration
st.set_page_config(
    page_title="Morocco Traffic Law RAG",
    page_icon="🇲🇦",
    layout="centered",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Premium Aesthetics & CSS Customization
# -----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&family=Outfit:wght@300;400;600;800&display=swap');

/* Apply font to app */
.stApp {
    font-family: 'Cairo', 'Outfit', sans-serif;
}

/* Premium Gradient Header */
.main-title {
    background: linear-gradient(135deg, #e60000 0%, #c41111 30%, #ffd700 70%, #d4af37 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.6rem;
    font-weight: 800;
    text-align: center;
    margin-bottom: 0.5rem;
    padding-bottom: 0.5rem;
}

.sub-title {
    font-size: 1.1rem;
    color: #888888;
    text-align: center;
    margin-bottom: 2rem;
    font-weight: 400;
}

/* Premium Card for Answers */
.answer-card {
    background-color: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
    margin-bottom: 2rem;
    border-right: 4px solid #ffd700;
    direction: rtl;
    line-height: 1.8;
}

/* Badges for sources */
.badge {
    padding: 4px 8px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 8px;
}
.badge-vec {
    background-color: rgba(30, 144, 255, 0.2);
    color: #1e90ff;
    border: 1px solid rgba(30, 144, 255, 0.3);
}
.badge-kw {
    background-color: rgba(46, 139, 87, 0.2);
    color: #2e8b57;
    border: 1px solid rgba(46, 139, 87, 0.3);
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Standalone Backend logic (SQLite + FAISS + Gemini)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_standalone_resources():
    # Load .env file manually if it exists to fetch GEMINI_API_KEY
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

    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    index = faiss.read_index(INDEX_PATH)
    embedder = SentenceTransformer(EMBED_MODEL)
    return con, index, embedder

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
        "article_id": int(row[0]),
        "article_no": str(row[1]),
        "article_title": row[2],
        "article_text": row[3],
        "chapter_title": row[4],
    }

def keyword_search(con, query: str, k: int = 5):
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
        return []

def retrieve_hybrid_standalone(con, embedder, index, query: str, topk_vec: int, topk_kw: int):
    kw_ids = keyword_search(con, query, k=topk_kw)
    q_emb = embedder.encode([query], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype=np.float32)
    scores, vec_ids = index.search(q_emb, topk_vec)

    vec_scores = {}
    vec_list = []
    for score, aid in zip(scores[0], vec_ids[0]):
        aid = int(aid)
        if aid == -1:
            continue
        vec_list.append(aid)
        vec_scores[aid] = float(score)

    merged = []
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

def call_gemini_standalone(prompt: str):
    gemini_model = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Please add it to the .env file or configuration.")
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=gemini_model, contents=prompt)
    return (resp.text or "").strip()

def run_standalone(q: str, topk_vec: int, topk_kw: int):
    con, index, embedder = load_standalone_resources()
    hits = retrieve_hybrid_standalone(con, embedder, index, q, topk_vec=topk_vec, topk_kw=topk_kw)
    
    contexts = []
    citations = []
    for src, article_id, score in hits:
        a = fetch_article(con, int(article_id))
        if not a:
            continue
        contexts.append(a)
        citations.append({
            "article_id": a["article_id"],
            "article_no": a["article_no"],
            "chapter_title": a.get("chapter_title"),
            "score": score,
            "source": src,
            "article_text": a["article_text"]
        })

    if not contexts:
        return {"question": q, "answer": "لا أعلم من النص المقدم. (لم يتم العثور على سياق)", "citations": []}

    prompt = make_prompt(q, contexts)
    answer = call_gemini_standalone(prompt)
    return {"question": q, "answer": answer, "citations": citations}

# -----------------------------------------------------------------------------
# User Interface (Streamlit)
# -----------------------------------------------------------------------------
st.markdown('<div class="main-title">🇲🇦 مدونة السير المغربية — RAG</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Moroccan Traffic Law Assistant (Hybrid RAG)</div>', unsafe_allow_html=True)

# Detect if standalone files are present
standalone_available = os.path.exists(DB_PATH) and os.path.exists(INDEX_PATH)

with st.sidebar:
    st.subheader("⚙️ Settings / الإعدادات")
    
    if standalone_available:
        run_mode = st.radio(
            "Run Mode / نمط التشغيل",
            ["Standalone (Direct)", "FastAPI Backend"],
            help="Standalone runs logic directly inside Streamlit (ideal for HF/Cloud). Backend connects to FastAPI."
        )
    else:
        st.info("FastAPI Backend mode active (standalone files missing).")
        run_mode = "FastAPI Backend"
        
    topk_vec = st.slider("TopK Vector (Semantic Search)", 1, 10, 5)
    topk_kw  = st.slider("TopK Keyword (FTS Match)", 0, 10, 5)
    
    st.divider()
    st.markdown("""
    **Developer Tip:**
    * Standalone mode uses cached resources to ensure fast response times.
    * Specify `API_URL` to point to a custom FastAPI server.
    """)

question = st.text_area(
    "Ask in Arabic, French, or English / اطرح سؤالك هنا:",
    placeholder="مثال: ما هي عقوبة عدم وضع حزام السلامة أثناء السياقة؟",
    height=120,
)

col1, col2 = st.columns([1, 1])
ask_btn = col1.button("Ask / اسأل", type="primary", use_container_width=True)
clear_btn = col2.button("Clear / مسح", use_container_width=True)

if clear_btn:
    st.session_state.pop("last", None)
    st.rerun()

def call_api(q: str):
    payload = {"question": q, "topk_vec": topk_vec, "topk_kw": topk_kw}
    r = requests.post(f"{API_URL}/ask", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()

if ask_btn and question.strip():
    with st.spinner("Searching articles + generating answer..."):
        try:
            if run_mode == "Standalone (Direct)":
                data = run_standalone(question.strip(), topk_vec, topk_kw)
            else:
                data = call_api(question.strip())
            st.session_state["last"] = data
        except requests.RequestException as e:
            detail = ""
            if e.response is not None:
                try:
                    detail = f" - {e.response.json().get('detail')}"
                except Exception:
                    detail = f" - {e.response.text}"
            st.error(f"API Error: {e}{detail}")
        except Exception as e:
            st.error(f"Error: {e}")

# Render response
data = st.session_state.get("last")
if data:
    st.subheader("💡 Answer / الإجابة")
    st.markdown(f'<div class="answer-card">{data.get("answer", "")}</div>', unsafe_allow_html=True)

    st.subheader("📚 Citations / المراجع المستند عليها")
    cits = data.get("citations", [])
    if not cits:
        st.info("No citations returned.")
    else:
        for i, c in enumerate(cits, 1):
            src = c.get("source", "VEC")
            badge_class = "badge-vec" if src == "VEC" else "badge-kw"
            badge_text = "Vector (Semantic)" if src == "VEC" else "Keyword (Exact)"
            
            art = c.get("article_no", c.get("article_id"))
            chap = c.get("chapter_title", "")
            score = c.get("score")
            score_text = f" | score={float(score):.3f}" if score is not None else ""

            header = f"المادة {art} {chap or ''}"
            
            with st.expander(f"{i}. {header}", expanded=(i == 1)):
                # Badges
                st.markdown(f'<span class="badge {badge_class}">{badge_text}</span>{score_text}', unsafe_allow_html=True)
                
                # Show text of the article
                art_text = c.get("article_text")
                if art_text:
                    st.markdown(f'<div style="direction: rtl; margin-top: 10px; line-height: 1.6;">{art_text}</div>', unsafe_allow_html=True)
                else:
                    st.json(c)