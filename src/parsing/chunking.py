import logging
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings

logger = logging.getLogger(__name__)

_text_splitter: Optional[RecursiveCharacterTextSplitter] = None


def _get_splitter() -> RecursiveCharacterTextSplitter:
    global _text_splitter
    if _text_splitter is None:
        _text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
    return _text_splitter


def chunk_text(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    splitter = _get_splitter()
    chunks = splitter.split_text(text)
    logger.debug("Split %d chars into %d chunks", len(text), len(chunks))
    return chunks


def chunk_documents(documents: list[dict]) -> list[dict]:
    chunked = []
    for doc in documents:
        text = doc.get("text", "") or doc.get("content", "")
        source = doc.get("source", doc.get("id", "unknown"))
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            chunked.append({
                "id": f"{source}_chunk_{i}",
                "source": source,
                "text": chunk,
                "chunk_index": i,
                **{k: v for k, v in doc.items() if k not in ("text", "content")},
            })
    logger.info("Chunked %d documents into %d chunks", len(documents), len(chunked))
    return chunked
