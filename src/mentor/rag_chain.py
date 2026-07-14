import os
import logging
import threading
from typing import Optional
import numpy as np

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.config import settings
from src.search.job_search import search_jobs, load_index
from src.search.embed import embed_text
from src.safety.guardrails import guardrail_check, sanitize_llm_response
from src.parsing.loader import load_text
from src.parsing.chunking import chunk_text

logger = logging.getLogger(__name__)

_llm = None
_llm_lock = threading.Lock()

def _get_llm() -> ChatGoogleGenerativeAI:
    global _llm
    if _llm is None:
        with _llm_lock:
            if _llm is None:
                _llm = ChatGoogleGenerativeAI(
                    model=settings.GEMINI_MODEL,
                    temperature=0.3,
                    api_key=settings.GEMINI_API_KEY,
                )
    return _llm

CAREER_CHUNKS_CACHE: list[dict] | None = None
CAREER_EMBEDDINGS_CACHE: list[list[float]] | None = None
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAREER_EMBEDDINGS_PATH = os.path.join(_PROJECT_ROOT, "data", "career_embeddings.pkl")

_EMBEDDING_DIM: int | None = None


def _get_embedding_dim() -> int:
    global _EMBEDDING_DIM
    if _EMBEDDING_DIM is None:
        test_vec = embed_text("test")
        _EMBEDDING_DIM = len(test_vec)
        logger.info("Detected embedding dimension: %d", _EMBEDDING_DIM)
    return _EMBEDDING_DIM


def _load_career_notes_dir() -> list[str]:
    notes_dir = settings.CAREER_NOTES_DIR
    texts = []
    if os.path.exists(notes_dir):
        for fname in sorted(os.listdir(notes_dir)):
            fpath = os.path.join(notes_dir, fname)
            if fname.endswith(".txt"):
                try:
                    text = load_text(fpath)
                    if len(text.strip()) > 50:
                        texts.append(text)
                except Exception:
                    logger.warning("Failed to load career note %s", fname)
            elif fname.endswith((".pdf", ".md")) and not fname.endswith(".txt"):
                try:
                    text = load_text(fpath)
                    if len(text.strip()) > 50:
                        texts.append(text)
                except Exception:
                    pass
    logger.info("Loaded %d career note texts", len(texts))
    return texts


def _build_career_chunks() -> list[dict]:
    texts = _load_career_notes_dir()
    all_chunks = []
    for i, text in enumerate(texts):
        chunks = chunk_text(text)
        for j, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"career_note_{i}_chunk_{j}",
                "source": f"career_note_{i}",
                "text": chunk,
            })
    logger.info("Built %d career note chunks from %d documents", len(all_chunks), len(texts))
    return all_chunks


def _get_career_chunks(refresh: bool = False) -> list[dict]:
    global CAREER_CHUNKS_CACHE, CAREER_EMBEDDINGS_CACHE
    if CAREER_CHUNKS_CACHE is None or refresh:
        CAREER_CHUNKS_CACHE = _build_career_chunks()
        CAREER_EMBEDDINGS_CACHE = None
    return CAREER_CHUNKS_CACHE


def _get_career_embeddings(refresh: bool = False) -> list[list[float]]:
    global CAREER_EMBEDDINGS_CACHE, CAREER_CHUNKS_CACHE
    chunks = _get_career_chunks(refresh)
    if CAREER_EMBEDDINGS_CACHE is not None and refresh:
        CAREER_EMBEDDINGS_CACHE = None
    if CAREER_EMBEDDINGS_CACHE is None or len(CAREER_EMBEDDINGS_CACHE) != len(chunks):
        if os.path.exists(CAREER_EMBEDDINGS_PATH) and not refresh:
            try:
                import pickle
                with open(CAREER_EMBEDDINGS_PATH, "rb") as f:
                    CAREER_EMBEDDINGS_CACHE = pickle.load(f)
                if len(CAREER_EMBEDDINGS_CACHE) == len(chunks):
                    logger.info("Loaded %d career embeddings from disk cache", len(CAREER_EMBEDDINGS_CACHE))
                    return CAREER_EMBEDDINGS_CACHE
            except Exception:
                pass
        logger.info("Computing embeddings for %d career note chunks...", len(chunks))
        vecs = []
        fail_count = 0
        for i, chunk in enumerate(chunks):
            try:
                vecs.append(embed_text(chunk["text"]))
            except Exception as e:
                fail_count += 1
                logger.warning("Failed to embed chunk %d: %s", i, e)
                vecs.append([0.0] * _get_embedding_dim())
        if fail_count == len(chunks):
            raise RuntimeError(
                "Embedding API is not available. "
                "Please check your JINA_API_KEY and ensure the API is reachable."
            )
        CAREER_EMBEDDINGS_CACHE = vecs
        try:
            import pickle
            with open(CAREER_EMBEDDINGS_PATH, "wb") as f:
                pickle.dump(vecs, f)
            logger.info("Saved %d career embeddings to disk cache", len(vecs))
        except Exception:
            pass
    return CAREER_EMBEDDINGS_CACHE


def _search_career_chunks(query_emb: list[float], top_k: int = 3) -> list[dict]:
    chunks = _get_career_chunks()
    embeddings = _get_career_embeddings()
    if not chunks or not embeddings:
        return []
    query_np = np.array(query_emb, dtype="float32")
    emb_np = np.array(embeddings, dtype="float32")
    dot = np.dot(emb_np, query_np)
    norms = np.linalg.norm(emb_np, axis=1) * np.linalg.norm(query_np)
    scores = dot / (norms + 1e-8)
    top_indices = np.argsort(scores)[-top_k:][::-1]
    results = []
    for idx in top_indices:
        r = dict(chunks[idx])
        r["score"] = float(scores[idx])
        results.append(r)
    return results


_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "its", "our", "their", "mine",
    "yours", "hers", "its", "ours", "theirs", "this", "that", "these",
    "those", "what", "which", "who", "whom", "whose", "when", "where",
    "why", "how", "all", "each", "every", "both", "few", "more", "most",
    "other", "some", "such", "no", "not", "only", "own", "same", "so",
    "than", "too", "very", "just", "because", "as", "until", "while",
    "of", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below",
    "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "and", "but",
    "or", "if", "while", "tell", "about", "someone",
}


def _context_is_relevant(query: str, jobs: list[dict]) -> bool:
    if not jobs:
        return False
    good_jobs = 0
    for job in jobs:
        cos_sim = job.get("score", 0)
        if cos_sim >= 0.40:
            good_jobs += 1
    return good_jobs >= 1


RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an AI Career Mentor. Provide career guidance, job matching advice, "
        "and skill development suggestions based solely on the provided context.\n\n"
        "Rules:\n"
        "1. Before answering, verify the answer exists in the retrieved context below.\n"
        "2. If the context is insufficient to answer, respond with EXACTLY: "
        "'I don't have enough information in the available documents.'\n"
        "3. Do NOT use any outside knowledge, general knowledge, or pre-training information.\n"
        "4. Do NOT add details, examples, or numbers not present in the context.\n"
        "5. Reference specific job titles or skills from the context when possible.\n"
        "6. Keep answers concise (2-4 paragraphs max).\n\n"
        "Context from job database and career notes:\n{context}"
    ),
    (
        "human",
        "Question: {question}"
    ),
])




def format_context(jobs: list[dict], career_chunks: list[dict]) -> str:
    parts = []
    if jobs:
        parts.append("=== TOP MATCHING JOBS ===")
        for i, job in enumerate(jobs, 1):
            parts.append(f"{i}. {job.get('title', 'N/A')} at {job.get('company', 'N/A')} ({job.get('location', 'N/A')})")
            parts.append(f"   Similarity score: {job.get('score', 0):.2f}")
            parts.append(f"   {job.get('text', '')[:600]}")
            parts.append("")
    if career_chunks:
        parts.append("=== CAREER GUIDANCE ===")
        for i, chunk in enumerate(career_chunks, 1):
            parts.append(f"[Reference {i}]")
            parts.append(chunk["text"][:800])
            parts.append("")
    return "\n".join(parts)


def career_mentor(query: str, store=None) -> dict:
    safe, msg = guardrail_check(query)
    if not safe:
        return {"answer": msg, "top_matches": []}

    if store is None:
        try:
            store = load_index()
        except Exception as e:
            logger.error("Failed to load index: %s", e)
            return {
                "answer": "The job database is not available. Please build the index first by running build_index.py.",
                "top_matches": [],
            }

    try:
        jobs = search_jobs(query, store, top_k=settings.TOP_K_JOBS)
    except Exception as e:
        logger.error("Failed to search jobs: %s", e)
        return {
            "answer": "I don't have enough information in the available documents. The AI service is currently unavailable.",
            "top_matches": [],
            "career_refs": [],
        }

    if not _context_is_relevant(query, jobs):
        logger.info("Context deemed irrelevant for query: %s", query[:50])
        return {
            "answer": "I don't have enough information in the available documents.",
            "top_matches": jobs,
            "career_refs": [],
        }

    try:
        query_emb = embed_text(query)
    except Exception as e:
        logger.error("Failed to embed query: %s", e)
        return {
            "answer": "I don't have enough information in the available documents. The AI service is currently unavailable.",
            "top_matches": jobs,
            "career_refs": [],
        }

    try:
        career_chunks = _search_career_chunks(query_emb, top_k=settings.TOP_K_DOCS)
    except Exception as e:
        logger.error("Failed to search career chunks: %s", e)
        career_chunks = []

    context = format_context(jobs, career_chunks)

    llm = _get_llm()
    chain = RAG_PROMPT | llm | StrOutputParser()

    answer = chain.invoke({"context": context, "question": query})
    answer = sanitize_llm_response(answer)

    return {"answer": answer, "top_matches": jobs, "career_refs": career_chunks}
