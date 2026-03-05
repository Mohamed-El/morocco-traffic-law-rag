.PHONY: venv install ingest db index chat api ui all clean

venv:
	python3 -m venv .venv

install:
	. .venv/bin/activate && pip install -r requirements.txt

ingest:
	. .venv/bin/activate && python -m src.ingest_pdf_ocr --pdf data/52_05_traffic_law.pdf --out artifacts/traffic_law_ocr.txt

db:
	. .venv/bin/activate && python -m src.build_db --pdf-text artifacts/traffic_law_ocr.txt --db artifacts/traffic_law.db

index:
	. .venv/bin/activate && python -m src.build_index --db artifacts/traffic_law.db --out artifacts/law.index --meta artifacts/law_meta.json

chat:
	. .venv/bin/activate && python -m src.chat --db artifacts/traffic_law.db --index artifacts/law.index --meta artifacts/law_meta.json

api:
	. .venv/bin/activate && python -m uvicorn src.api:app --reload

ui:
	. .venv/bin/activate && streamlit run src/app.py

all: ingest db index

clean:
	rm -rf artifacts/*