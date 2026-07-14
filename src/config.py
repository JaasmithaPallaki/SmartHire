import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class Settings:
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")
    JINA_API_KEY: str = os.getenv("JINA_API_KEY", "")
    JINA_EMBEDDING_MODEL: str = os.getenv("JINA_EMBEDDING_MODEL", "jina-embeddings-v3")
    DATA_DIR: str = os.getenv("DATA_DIR", "data")
    RESUME_DIR: str = os.getenv("RESUME_DIR", "data/resumes")
    JOB_DIR: str = os.getenv("JOB_DIR", "data/jobs")
    CAREER_NOTES_DIR: str = os.getenv("CAREER_NOTES_DIR", "data/career_notes")
    VECTORSTORE_DIR: str = os.getenv("VECTORSTORE_DIR", "vectorstore")
    FAISS_INDEX_PATH: str = os.path.join(VECTORSTORE_DIR, "jobs.faiss")
    FAISS_METADATA_PATH: str = os.path.join(VECTORSTORE_DIR, "metadata.pkl")
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_JOBS: int = 5
    TOP_K_DOCS: int = 3
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    def validate(self) -> None:
        missing = []
        if not self.GEMINI_API_KEY:
            missing.append("GEMINI_API_KEY")
        if not self.JINA_API_KEY:
            missing.append("JINA_API_KEY")
        if missing:
            msg = f"Missing required environment variables: {', '.join(missing)}"
            logger.error(msg)
            raise ValueError(msg)


settings = Settings()
