import fitz
import re
from pathlib import Path

pdf_dir = Path("D:\\SMARTHIRE-GENAI\\data\\career_notes")

for pdf_path in sorted(pdf_dir.glob("*.pdf")):
    if pdf_path.stem == "extract_text":
        continue
    txt_path = pdf_path.with_suffix(".txt")
    doc = fitz.open(pdf_path)
    text = "".join(page.get_text() for page in doc)
    doc.close()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    txt_path.write_text(text, encoding="utf-8")
    print(f"Extracted: {pdf_path.name} -> {txt_path.name} ({len(text)} chars)")
