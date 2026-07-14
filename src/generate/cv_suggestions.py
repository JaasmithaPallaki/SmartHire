import json
import logging
import threading
import time
from typing import Optional

import google.genai as genai
from google.genai import types
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

from src.config import settings
from src.generate.prompts import CV_SUGGESTION_SYSTEM_PROMPT, CV_SUGGESTION_USER_PROMPT
from src.parsing.loader import load_text

logger = logging.getLogger(__name__)

_client = None
_lock = threading.Lock()

def _get_client():
    global _client
    if _client is None:
        with _lock:
            if _client is None:
                _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


class CVSuggestionResult(BaseModel):
    missing_keywords: list[str] = Field(default_factory=list)
    skill_gaps: list[str] = Field(default_factory=list)
    experience_alignment: str = ""
    formatting_suggestions: list[str] = Field(default_factory=list)
    summary: str = ""
    rewritten_summary: str = Field(
        default="",
        description="A rewritten 2-4 sentence professional summary tailored to the target job, ATS-friendly",
    )


def get_cv_suggestions(
    resume_text: str,
    job_description: str,
) -> CVSuggestionResult:
    client = _get_client()

    user_prompt = CV_SUGGESTION_USER_PROMPT.format(
        job_description=job_description,
        resume_text=resume_text,
    )

    config = types.GenerateContentConfig(
        system_instruction=CV_SUGGESTION_SYSTEM_PROMPT,
        temperature=0.2,
        response_mime_type="application/json",
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )

    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=user_prompt,
                config=config,
            )
            break
        except genai_errors.ServerError as e:
            if e.code == 503 and attempt < 3:
                wait = 2 ** (attempt + 1)
                logger.info("[%s] Retry %d/3 after 503...", time.strftime("%Y-%m-%d %H:%M:%S"), attempt + 1)
                time.sleep(wait)
            elif e.code == 429:
                wait = 60
                error_details = (e.details or {}).get("error", {}).get("details", [])
                for d in error_details:
                    if isinstance(d, dict) and d.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                        delay_str = d.get("retry_delay", "")
                        if delay_str.endswith("s"):
                            parsed = delay_str.rstrip("s")
                            if parsed.isdigit():
                                wait = int(parsed)
                        break
                logger.info("[%s] Retry after 429 for %d seconds...", time.strftime("%Y-%m-%d %H:%M:%S"), wait)
                time.sleep(wait)
            else:
                raise RuntimeError(
                    "Gemini API is temporarily busy. Please try again in a minute."
                )
        except genai_errors.ClientError:
            raise
        except genai_errors.APIError:
            raise
        except Exception:
            raise
    else:
        raise RuntimeError(
            "Gemini API is temporarily busy. Please try again in a minute."
        )

    try:
        data = response.parsed
        if data is None:
            data = json.loads(response.text.strip())
    except Exception:
        logger.exception("Failed to parse Gemini response as JSON")
        data = {}

    return CVSuggestionResult(**data)


def get_cv_suggestions_from_files(
    resume_path: str,
    job_description_path: str,
) -> CVSuggestionResult:
    logger.info("Generating CV suggestions for %s against %s", resume_path, job_description_path)
    resume_text = load_text(resume_path)
    job_text = load_text(job_description_path)
    return get_cv_suggestions(resume_text, job_text)
