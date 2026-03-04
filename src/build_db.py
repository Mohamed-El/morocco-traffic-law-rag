import argparse
import re
import sqlite3
from pathlib import Path
from typing import List, Tuple, Optional

CHAPTER_RE = re.compile(r"(?:^|\n)\s*الباب\s+([^\n]+)", re.MULTILINE)
ARTICLE_RE = re.compile(r"(?:^|\n)\s*المادة\s+(\d+)\s*(?:\n|$)", re.MULTILINE)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  source_pdf TEXT NOT NULL,
  language TEXT DEFAULT 'ar'
);

CREATE TABLE IF NOT EXISTS chapters (
  chapter_id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id INTEGER NOT NULL,
  chapter_no INTEGER,
  chapter_title TEXT,
  start_offset INTEGER,
  end_offset INTEGER,
  FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);

CREATE TABLE IF NOT EXISTS articles (
  article_id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id INTEGER NOT NULL,
  chapter_id INTEGER,
  article_no INTEGER NOT NULL,
  article_title TEXT,
  article_text TEXT NOT NULL,
  start_offset INTEGER,
  end_offset INTEGER,
  FOREIGN KEY (doc_id) REFERENCES documents(doc_id),
  FOREIGN KEY (chapter_id) REFERENCES chapters(chapter_id)
);

CREATE INDEX IF NOT EXISTS idx_articles_doc_article ON articles(doc_id, article_no);
CREATE INDEX IF NOT EXISTS idx_articles_chapter ON articles(chapter_id);
"""


def init_db(con: sqlite3.Connection):
    con.executescript(SCHEMA_SQL)
    con.commit()


def insert_document(con: sqlite3.Connection, title: str, source_pdf: str, lang: str) -> int:
    cur = con.execute(
        "INSERT INTO documents(title, source_pdf, language) VALUES (?, ?, ?)",
        (title, source_pdf, lang),
    )
    con.commit()
    return cur.lastrowid


def find_chapters(text: str) -> List[Tuple[int, int, str, int]]:
    ms = list(CHAPTER_RE.finditer(text))
    out = []
    for i, m in enumerate(ms):
        start = m.start()
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        title = ("الباب " + m.group(1)).strip()
        out.append((start, end, title, i + 1))
    return out


def insert_chapters(con: sqlite3.Connection, doc_id: int, chapters):
    rows = []
    for start, end, title, no in chapters:
        cur = con.execute(
            "INSERT INTO chapters(doc_id, chapter_no, chapter_title, start_offset, end_offset) "
            "VALUES (?, ?, ?, ?, ?)",
            (doc_id, no, title, start, end),
        )
        rows.append({"chapter_id": cur.lastrowid, "start": start, "end": end})
    con.commit()
    return rows


def chapter_id_for_offset(chapter_rows, offset: int) -> Optional[int]:
    for ch in chapter_rows:
        if ch["start"] <= offset < ch["end"]:
            return ch["chapter_id"]
    return None


def split_articles(text: str) -> List[Tuple[int, int, int, str]]:
    ms = list(ARTICLE_RE.finditer(text))
    out = []
    for i, m in enumerate(ms):
        start = m.start()
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        article_no = int(m.group(1))
        chunk = text[start:end].strip()
        out.append((article_no, start, end, chunk))
    return out


def insert_articles(con: sqlite3.Connection, doc_id: int, chapter_rows, articles):
    for article_no, start, end, article_text in articles:
        ch_id = chapter_id_for_offset(chapter_rows, start) if chapter_rows else None
        con.execute(
            "INSERT INTO articles(doc_id, chapter_id, article_no, article_title, article_text, start_offset, end_offset) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (doc_id, ch_id, article_no, f"المادة {article_no}", article_text, start, end),
        )
    con.commit()


def ensure_fts(con: sqlite3.Connection):
    # FTS5 virtual table (fast keyword search)
    con.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts
        USING fts5(
            article_id UNINDEXED,
            article_text,
            tokenize = 'unicode61 remove_diacritics 2'
        );
    """)

    # Rebuild FTS content from articles (safe to re-run)
    con.execute("DELETE FROM articles_fts;")
    con.execute("""
        INSERT INTO articles_fts(article_id, article_text)
        SELECT article_id, article_text FROM articles;
    """)
    con.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="Path to cleaned OCR text file")
    ap.add_argument("--db", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--lang", default="ar")
    args = ap.parse_args()

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)

    with open(args.text, "r", encoding="utf-8") as f:
        text = f.read()

    con = sqlite3.connect(args.db)
    try:
        init_db(con)
        doc_id = insert_document(con, args.title, args.source, args.lang)

        chapters = find_chapters(text)
        chapter_rows = insert_chapters(con, doc_id, chapters) if chapters else []
        articles = split_articles(text)

        insert_articles(con, doc_id, chapter_rows, articles)

        ensure_fts(con)

        print(f"DB built: {args.db}")
        print(f"doc_id={doc_id} chapters={len(chapter_rows)} articles={len(articles)}")

        if len(articles) == 0:
            print("WARNING: 0 articles found. Your OCR text likely doesn't contain lines like 'المادة 1'.")

    finally:
        con.close()


if __name__ == "__main__":
    main()