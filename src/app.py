import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Morocco Traffic Law RAG", layout="wide")
st.title("🇲🇦 Moroccan Traffic Law Assistant (RAG)")

with st.sidebar:
    st.subheader("Settings")
    topk_vec = st.slider("TopK (Vector)", 1, 10, 5)
    topk_kw  = st.slider("TopK (Keyword)", 0, 10, 5)
    st.caption("Tip: set Keyword=0 to test vector-only.")

question = st.text_area(
    "Ask in Arabic (or French/English):",
    placeholder="مثال: ما عقوبة انتحال اسم أو صفة قصد الحصول على كشف للبيانات المسجلة؟",
    height=120,
)

col1, col2 = st.columns([1, 1])
ask_btn = col1.button("Ask", type="primary")
clear_btn = col2.button("Clear")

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
            data = call_api(question.strip())
            st.session_state["last"] = data
        except requests.RequestException as e:
            st.error(f"API error: {e}")
        except Exception as e:
            st.error(f"Unexpected error: {e}")

data = st.session_state.get("last")
if data:
    st.subheader("Answer")
    st.write(data.get("answer", ""))

    st.subheader("Citations")
    cits = data.get("citations", [])
    if not cits:
        st.info("No citations returned.")
    else:
        for i, c in enumerate(cits, 1):
            badge = f"{c.get('source','')}"
            art = c.get("article_no", c.get("article_id"))
            chap = c.get("chapter_title", "")
            score = c.get("score", None)

            header = f"{i}. المادة {art}"
            if chap:
                header += f" — {chap}"
            header += f"  [{badge}]"
            if score is not None:
                header += f"  score={float(score):.3f}"

            with st.expander(header, expanded=(i == 1)):
                st.json(c)