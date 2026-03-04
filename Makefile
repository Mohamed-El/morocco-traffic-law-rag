.PHONY: setup ocr db index chat eval clean

setup:
	python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

ocr:
	. .venv/bin/activate && python -m src.ingest_pdf_ocr --pdf data/52_05_traffic_law.pdf --out artifacts/traffic_law_ocr.txt --dpi 200

db:
	. .venv/bin/activate && python -m src.build_db --text artifacts/traffic_law_ocr.txt --db artifacts/traffic_law.db --title "Morocco Traffic Law 52_05" --source "52_05_traffic_law.pdf"

index:
	. .venv/bin/activate && python -m src.build_index --db artifacts/traffic_law.db --out-index artifacts/law.index --out-meta artifacts/law_meta.json --report artifacts/build_report.json

chat:
	. .venv/bin/activate && python -m src.chat --db artifacts/traffic_law.db --index artifacts/law.index --meta artifacts/law_meta.json

eval:
	. .venv/bin/activate && python -m src.eval_smoke --db artifacts/traffic_law.db --index artifacts/law.index --meta artifacts/law_meta.json --out artifacts/smoke_test.json

clean:
	rm -f artifacts/*.index artifacts/*.json artifacts/*.db artifacts/*.txt