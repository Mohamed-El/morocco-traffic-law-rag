# Morocco Traffic Law RAG (Arabic)

A production-style RAG chatbot over Moroccan traffic law:
- OCR (Arabic) -> cleaned text
- SQLite source of truth: documents -> chapters -> articles
- FAISS (ID-mapped) semantic search over articles
- Gemini generation grounded in retrieved legal text

## Setup
- Install system deps: tesseract-ocr, tesseract-ocr-ara, poppler-utils
- Python deps:
  pip install -r requirements.txt

## Run
make ocr
make db
make index
make chat

## Artifacts
- artifacts/traffic_law.db
- artifacts/law.index
- artifacts/law_meta.json
- artifacts/build_report.json