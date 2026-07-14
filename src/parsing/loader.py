import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _load_pdf(path: Path) -> str:
    try:
        import fitz
    except ImportError:
        raise ImportError("PyMuPDF is required for PDF loading. Install with: pip install PyMuPDF")

    text_parts: list[str] = []
    doc = fitz.open(path)
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n".join(text_parts).strip()


def _load_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required for DOCX loading. Install with: pip install python-docx")

    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs).strip()


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
}


def load_text(path: str | Path) -> str:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{path.suffix}'. "
            f"Supported: {', '.join(sorted(_SUPPORTED_EXTENSIONS))}"
        )

    logger.info("Loading file: %s", path)
    text = _LOADERS[path.suffix](path)
    logger.info("Loaded %d characters from %s", len(text), path.name)
    return text
