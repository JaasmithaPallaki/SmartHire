import json
import logging
import re
import threading
import time
from typing import Optional

import google.genai as genai
from google.genai import types
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

from src.config import settings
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


class ParsedResume(BaseModel):
    candidate_name: Optional[str] = Field(None, description="Full name of the candidate")
    email: Optional[str] = Field(None, description="Email address")
    phone: Optional[str] = Field(None, description="Phone number")
    skills: list[str] = Field(default_factory=list, description="List of technical and soft skills")
    experience: list[str] = Field(default_factory=list, description="Work experience entries")
    education: list[str] = Field(default_factory=list, description="Education entries")
    target_role: Optional[str] = Field(None, description="Target or desired role from resume")


_EXTRACTION_PROMPT = """\
You are a resume parsing assistant. Extract the following fields from the resume text below.

- candidate_name: Full name of the candidate (use null if not found)
- email: Email address (use null if not found)
- phone: Phone number (use null if not found)
- skills: List of technical and soft skills
- experience: List of work experience entries
- education: List of education entries
- target_role: Target or desired role from resume (use null if not found)

Resume text:
{resume_text}
"""


def _strip_markdown_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_json_object(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    brace_depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if start == -1:
                start = i
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0 and start != -1:
                candidate = text[start:i+1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    start = -1
    return None


def _parse_response(response) -> dict:
    if response.parsed is not None:
        data = response.parsed
        logger.info("Parsed via SDK structured output: %s", type(data).__name__)
        if isinstance(data, BaseModel):
            return data.model_dump()
        if isinstance(data, dict):
            return data

    raw = response.text
    logger.info("SDK parsed returned None; falling back to response.text (first 500 chars): %s", raw[:500])

    cleaned = _strip_markdown_fences(raw)
    data = _extract_json_object(cleaned)
    if data is not None:
        logger.info("Parsed JSON successfully from response.text")
        return data

    raise ValueError(
        "Gemini response is not valid JSON. "
        f"finish_reason={getattr(response.candidates[0], 'finish_reason', 'N/A') if response.candidates else 'N/A'}. "
        f"Raw text: {raw[:500]}"
    )


def parse_resume_text(resume_text: str) -> ParsedResume:
    logger.info("Creating Gemini client...")
    client = _get_client()
    logger.info("Gemini client created.")

    config = types.GenerateContentConfig(
        temperature=0.1,
        response_mime_type="application/json",
        response_schema=ParsedResume,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )

    prompt = _EXTRACTION_PROMPT.format(resume_text=resume_text)

    logger.info("Calling generate_content at %s", time.strftime("%H:%M:%S"))
    start = time.time()
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config=config,
            )
            logger.info("generate_content returned at %s", time.strftime("%H:%M:%S"))
            elapsed = time.time() - start
            logger.info("Elapsed: %.2f seconds", elapsed)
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
                elapsed = time.time() - start
                logger.info("generate_content failed after %.2f seconds: %s", elapsed, e)
                raise RuntimeError(
                    "Gemini API is temporarily busy. Please try again in a minute."
                )
        except genai_errors.ClientError as e:
            elapsed = time.time() - start
            logger.info("generate_content failed after %.2f seconds: %s", elapsed, e)
            raise
        except genai_errors.APIError as e:
            elapsed = time.time() - start
            logger.info("generate_content failed after %.2f seconds: %s", elapsed, e)
            raise
        except Exception as e:
            elapsed = time.time() - start
            logger.info("generate_content failed after %.2f seconds: %s", elapsed, e)
            raise
    else:
        elapsed = time.time() - start
        logger.info("generate_content failed after %.2f seconds: exhausted retries")
        raise RuntimeError(
            "Gemini API is temporarily busy. Please try again in a minute."
        )

    parsed = response.parsed
    if isinstance(parsed, ParsedResume):
        return parsed

    if isinstance(parsed, BaseModel):
        return ParsedResume(**parsed.model_dump())

    if isinstance(parsed, dict):
        return ParsedResume(**parsed)

    logger.info("response.parsed is None/unexpected; falling back to _parse_response")
    data = _parse_response(response)
    return ParsedResume(**data)


def parse_resume_file(path: str) -> ParsedResume:
    logger.info("Parsing resume file: %s", path)
    text = load_text(path)
    return parse_resume_text(text)
