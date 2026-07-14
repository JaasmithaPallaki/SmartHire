import logging
import time
import threading

import requests

from src.config import settings

logger = logging.getLogger(__name__)

_request_counter = 0
_lock = threading.Lock()

JINA_API_URL = "https://api.jina.ai/v1/embeddings"
MAX_RETRIES = 5
BACKOFF_BASE = 2.0


def _call_jina(texts: list[str]) -> list[list[float]]:
    headers = {
        "Authorization": f"Bearer {settings.JINA_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.JINA_EMBEDDING_MODEL,
        "input": texts,
    }
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(JINA_API_URL, headers=headers, json=payload, timeout=60)
        except requests.RequestException as e:
            last_exc = e
            logger.warning("HTTP request failed (attempt %d/%d): %s", attempt, MAX_RETRIES, e)
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE ** attempt)
                continue
            raise RuntimeError(f"Embedding request failed after {MAX_RETRIES} retries: {e}") from e

        if resp.status_code == 200:
            data = resp.json()
            items = data.get("data", [])
            items.sort(key=lambda x: x.get("index", 0))
            return [item["embedding"] for item in items]

        if resp.status_code == 429:
            logger.warning(
                "Rate limited (attempt %d/%d, HTTP 429): %s",
                attempt, MAX_RETRIES, resp.text,
            )
            last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
            if attempt < MAX_RETRIES:
                delay = BACKOFF_BASE ** attempt
                logger.info("Retrying in %.0fs...", delay)
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"Jina embedding API returned HTTP {resp.status_code} "
                f"after {MAX_RETRIES} retries: {resp.text}"
            )

        logger.error("Jina API error (HTTP %d): %s", resp.status_code, resp.text)
        raise RuntimeError(
            f"Jina embedding API returned HTTP {resp.status_code}: {resp.text}"
        )

    raise RuntimeError("Unexpected error in _call_jina") from last_exc


def embed_text(text: str) -> list[float]:
    global _request_counter
    with _lock:
        _request_counter += 1
        c = _request_counter
    logger.info("Embedding request #%d (query)", c)
    try:
        result = _call_jina([text])
        return result[0]
    except Exception as e:
        logger.error("Embedding error type: %s", type(e).__name__)
        logger.error("Full message: %s", e)
        raise RuntimeError("Embedding failed") from e


def embed_documents(texts: list[str]) -> list[list[float]]:
    global _request_counter
    with _lock:
        _request_counter += 1
        c = _request_counter
    logger.info("Embedding request #%d (batch of %d)", c, len(texts))
    try:
        return _call_jina(texts)
    except Exception as e:
        logger.error("Embedding error type: %s", type(e).__name__)
        logger.error("Full message: %s", e)
        raise RuntimeError("Embedding failed") from e
