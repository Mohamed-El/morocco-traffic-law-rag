import argparse
import gc
import re
from pathlib import Path

from PyPDF2 import PdfReader
from pdf2image import convert_from_path
import pytesseract


def clean_arabic_text(text: str) -> str:
    text = text.replace("\x0c", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    cleaned_lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        arabic_count = len(re.findall(r"[\u0600-\u06FF]", s))
        if arabic_count < 3 and len(s) > 12:
            continue
        cleaned_lines.append(s)

    return "\n".join(cleaned_lines).strip()


def ocr_streaming(pdf_path: str, out_path: str, dpi: int = 200):
    reader = PdfReader(pdf_path)
    page_count = len(reader.pages)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for page in range(1, page_count + 1):
            print(f"OCR page {page}/{page_count}")

            images = convert_from_path(
                pdf_path,
                dpi=dpi,
                first_page=page,
                last_page=page,
            )

            img = images[0]
            text = pytesseract.image_to_string(
                img,
                lang="ara",
                config="--oem 1 --psm 6",
            )

            f.write(text + "\n\n")

            del images, img
            gc.collect()

    # Clean in-place (keeps pipeline simple)
    with open(out_path, "r", encoding="utf-8") as f:
        raw = f.read()
    cleaned = clean_arabic_text(raw)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(cleaned)

    print(f"Saved cleaned OCR text: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    ocr_streaming(args.pdf, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()