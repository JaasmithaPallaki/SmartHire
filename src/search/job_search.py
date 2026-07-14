import os
import re
import csv
import json
import pickle
import logging
import pandas as pd
from typing import Optional
from collections import Counter

from src.config import settings
from src.search.embed import embed_text
from vectorstore.faiss_store import FAISSStore

logger = logging.getLogger(__name__)

# Words/phrases that indicate a line is a company name, not a job title
_COMPANY_INDICATORS = [
    "company", "corporation", "inc", "llc", "ltd",
    "capital one", "jlg", "oshkosh",
    "jll", "cbts", "insight global", "randstad", "robert half",
]


def _is_company_name(text: str) -> bool:
    lower = text.lower()
    for indicator in _COMPANY_INDICATORS:
        if len(indicator.split()) > 1:
            if indicator in lower:
                return True
        elif re.search(rf'\b{re.escape(indicator)}\b', lower):
            return True
    return False


# Patterns that indicate the first line is NOT a real job title
_GENERIC_FIRST_LINE = [
    "description", "schedule", "company description", "job details", "job details:",
    "our", "address:", "address", "overview", "who we are", "job description",
    "summary", "introduction", "your", "position summary", "about us",
    "company overview", "what we offer", "why join us", "the role",
    "about the role", "key responsibilities", "requirements",
    "looking for", "we are", "must have", "must be", "must know",
    "apply", "work with", "work on", "the ideal", "ideal candidate",
    "qualified", "experience required", "years of experience",
    "hiring", "posted", "department", "location:",
    "job summary", "show more", "about ", "about", "company name",
    "position description", "job description",
    "location", "remote", "type:", "job type:",
    "employment type", "schedule:", "shift:",
    "education:", "qualifications:", "qualification:",
    "responsibilities:", "duties:", "role:",
    "we are looking", "we are seeking", "we are hiring",
    "join our team", "join us", "about the company",
    "company:", "industry:", "reports to", "travel:",
]

# Phrases that mark a line as non-title regardless of position
_GENERIC_ANYWHERE = [
    "experience required",
    "years of experience",
    "experience in",
    "experience with",
    "equivalent experience",
    "responsibilities include",
    "what you'll do",
    "what you will do",
    "the candidate",
    "we are looking for",
    "we are seeking",
    "ideal candidate",
    "job description",
    "position description",
    "about the",
    "join our team",
    "be part of",
    "now hiring",
]

# Verb phrases that indicate a line is a bullet point, not a job title
_VERB_PREFIXES = [
    "mentor", "develop", "build", "create", "manage", "lead", "drive",
    "design", "implement", "administer", "support", "coordinate", "provide",
    "establish", "ensure", "maintain", "monitor", "perform", "review",
    "identify", "participate", "collaborate", "communicate", "contribute",
    "ability to", "able to", "responsible for", "experience in",
    "experience leading", "experience managing", "experience working",
    "experience developing", "experience building",
    "required:", "preferred:", "must have", "minimum of",
]

# Non-title phrases that are clearly not job titles
_NON_TITLE_PATTERNS = [
    "date posted", "show more", "show less", "job title:", "position:",
    "role:", "department:", "location:", "posted:", "job id:",
    "job number:", "requisition id:", "job type:", "employment type:",
    "about the company", "company overview", "what we offer",
    "why join us", "who we are",
]



# Tech keywords to prioritize relevant jobs
_TECH_KEYWORDS = [
    "python", "java", "javascript", "typescript", "software engineer",
    "software developer", "data scientist", "data engineer", "data analyst",
    "cloud", "aws", "azure", "gcp", "devops", "machine learning",
    "deep learning", "sql", "full stack", "frontend", "backend",
    "react", "angular", "vue", "node", "docker", "kubernetes",
    "terraform", "ci/cd", "api", "microservice", "database",
    "system administrator", "it support", "cyber", "security",
    "artificial intelligence", "nlp", "computer vision",
    "embedded", "firmware", "mobile developer", "ios", "android",
    "product manager", "technical lead", "architect", "scrum master",
    "agile", "sre", "site reliability", "infrastructure",
    "linux", "unix", "bash", "shell", "git", "jenkins",
]


def _is_generic_first_line(line: str) -> bool:
    ll = line.lower().strip().rstrip(":")
    if len(ll) < 4:
        return True
    if ll in _GENERIC_FIRST_LINE:
        return True
    if any(ll.startswith(p) for p in _GENERIC_FIRST_LINE):
        return True
    if any(p in ll for p in _GENERIC_ANYWHERE):
        return True
    return False


def _extract_title_from_summary_improved(summary: str) -> str:
    if not summary:
        return ""
    lines = [l.strip() for l in summary.split("\n") if l.strip()]
    if not lines:
        return ""

    first = lines[0].rstrip(":")
    first_valid = (
        not _is_generic_first_line(first)
        and len(first) >= 5
        and not _is_company_name(_clean_title(first))
    )
    if first_valid:
        return first

    # Scan deeper: score candidates and pick the most title-like line
    best = None
    best_score = -1
    for line in lines:
        l = line.rstrip(":")
        if _is_generic_first_line(l) or len(l) < 5 or _is_company_name(_clean_title(l)):
            continue
        if len(l) > 100:
            continue
        if not re.match(r'^[A-Za-z]', l) or re.match(r'^https?://', l):
            continue
        score = 0
        # Prefer shorter, focused titles (a real title is rarely > 60 chars)
        if len(l) <= 60:
            score += 10
        # Strong bonus for role-descriptive keywords
        lower_l = l.lower()
        role_words = ["engineer", "developer", "scientist", "analyst", "manager",
                      "architect", "intern", "specialist", "consultant", "lead",
                      "director", "coordinator", "administrator", "technician"]
        for rw in role_words:
            if re.search(rf'\b{re.escape(rw)}(s)?\b', lower_l):
                score += 20
                break
        # Bonus for tech keywords
        for kw in _TECH_KEYWORDS:
            if kw in lower_l:
                score += 15
                break
        # Penalty for lines with generic description words
        generic_words = ["job", "position", "role", "description", "summary",
                         "responsibilities", "qualifications", "requirements"]
        for gw in generic_words:
            # Penalize if the line is primarily descriptive (e.g., "Job Description")
            if re.search(rf'\b{re.escape(gw)}\b', lower_l):
                score -= 5
                break
        if score > best_score:
            best_score = score
            best = l

    if best is not None:
        return best

    return ""


def _extract_title_from_url(url: str) -> str:
    if pd.notna(url) and "/view/" in url:
        parts = url.split("/view/")[-1].split("-")
        if parts and parts[-1].isdigit():
            parts = parts[:-1]
        title = " ".join(parts).replace("-at-", " at ").replace("-", " ").title()
        return title
    return ""


_GENERIC_TITLE_PREFIXES = [
    "company name:",
    "company:",
    "about:",
    "position description:",
    "job description:",
    "description:",
    "job details:",
    "job title:",
]

# Titles that are clearly not real job titles (single words or short phrases)
_BAD_TITLES = {
    "required", "preferred", "qualifications", "responsibilities",
    "description", "schedule", "overview", "summary", "position",
    "show more", "show less", "date posted", "job summary",
    "introduction", "about", "details", "information",
    "experience", "education", "skills", "requirements",
    "company", "location", "department", "type", "status",
    "posted", "apply", "referrals", "benefits", "what we offer",
    "why join us", "who we are", "the role", "about us",
    "our company", "about the company", "job details",
    "minimum qualifications", "basic qualifications",
    "preferred qualifications", "key responsibilities",
    "typical day", "what you'll do", "what you will do",
    "about the role", "position summary", "role summary",
}



def _clean_title(title: str) -> str:
    title = title.strip()
    for prefix in _GENERIC_TITLE_PREFIXES:
        if title.lower().startswith(prefix):
            title = title[len(prefix):].strip()
            break
        # Also handle space-before-colon variant (e.g. "Job Title : ")
        if prefix.endswith(":"):
            spaced = prefix[:-1] + " :"
            if title.lower().startswith(spaced):
                title = title[len(spaced):].strip()
                break
    return title


def _is_valid_title(title: str) -> bool:
    lower = title.lower()
    # Reject generic description phrases
    for phrase in ("company name", "job description", "position description", "description",
                    "job summary", "show more"):
        if phrase in lower:
            return False
    # Reject company names
    if _is_company_name(title):
        return False
    # Reject overly long titles
    if len(title.split()) > 8:
        return False
    # Reject titles that are clearly not real job titles
    if lower in _BAD_TITLES:
        return False
    return True


def _score_job_quality(title: str, summary: str) -> int:
    score = 0
    if len(title) >= 5:
        score += 10
    if len(title) >= 15:
        score += 5
    if summary and len(summary) > 500:
        score += 10
    if summary and len(summary) > 1000:
        score += 5
    # Tech keyword bonus (heavier weight in title)
    text = (title + " " + summary).lower()
    for kw in _TECH_KEYWORDS:
        if kw in text:
            score += 3
    # Extra bonus if role keyword is in the title itself
    lower_title = title.lower()
    role_words = ["engineer", "developer", "scientist", "analyst", "manager",
                  "architect", "intern", "specialist", "consultant", "lead",
                  "director", "coordinator", "administrator", "technician"]
    for rw in role_words:
        if re.search(rf'\b{re.escape(rw)}(s)?\b', lower_title):
            score += 10
            break
    return score


def _is_junk_job(title: str, summary: str) -> bool:
    if not title or len(title) < 5:
        return True
    if re.match(r'^\d{5}', title):
        return True
    if re.match(r'^[a-z]{2,10}\.$', title.lower()):
        return True
    lower = title.lower()
    if lower in _BAD_TITLES:
        return True
    for pattern in _NON_TITLE_PATTERNS:
        if pattern in lower:
            return True
    if not summary or len(summary.strip()) < 100:
        return True
    # Require a role-descriptive word with word boundaries to avoid false positives
    role_words = ["engineer", "developer", "scientist", "analyst", "manager",
                  "architect", "intern", "specialist", "consultant", "lead",
                  "director", "coordinator", "administrator", "technician",
                  "head of", "vp", "vice president", "president", "chief",
                  "associate", "staff", "principal", "senior", "junior"]
    role_re = re.compile(r'(?<!\w)(' + '|'.join(re.escape(rw) + '(s)?' for rw in role_words) + r')(?!\w)')
    has_role = bool(role_re.search(lower))
    if not has_role:
        return True
    # Verb prefix check with word boundary to avoid matching nouns like "manager" vs "manage"
    for prefix in _VERB_PREFIXES:
        if re.match(rf'^{re.escape(prefix)}\b', lower):
            # "lead" is ambiguous (job role vs verb); allow it if another role word is present
            if prefix == "lead":
                other_roles = [rw for rw in role_words if rw != "lead"]
                other_re = re.compile(r'(?<!\w)(' + '|'.join(re.escape(rw) + '(s)?' for rw in other_roles) + r')(?!\w)')
                if other_re.search(lower):
                    continue
            return True
    return False


def load_jobs_from_csv(csv_path: Optional[str] = None, max_jobs: int = 100) -> list[dict]:
    summary_path = os.path.join(settings.JOB_DIR, "job_summary.csv")
    skills_path = os.path.join(settings.JOB_DIR, "job_skills.csv")
    listings_path = os.path.join(settings.JOB_DIR, "linkedin_job_postings.csv")

    skills_map = {}
    if os.path.exists(skills_path):
        try:
            sdf = pd.read_csv(skills_path, engine="python", nrows=5000)
            skills_map = dict(zip(sdf["job_link"], sdf["job_skills"]))
        except Exception as e:
            logger.warning("Could not load job_skills.csv: %s", e)

    if os.path.exists(summary_path):
        try:
            return _load_from_summary_csv(summary_path, skills_map, max_jobs)
        except Exception as e:
            logger.warning("Could not load job_summary.csv: %s", e)

    # Fallback
    if csv_path is None:
        csv_path = listings_path

    if not os.path.exists(csv_path):
        logger.error("No job data found at %s", csv_path)
        return []

    return _load_from_listings_csv(csv_path, max_jobs)


def _load_from_summary_csv(summary_path: str, skills_map: dict, max_jobs: int) -> list[dict]:
    candidates = []
    # Scan CSV in chunks, collecting quality candidates
    # Use chunksize to avoid loading 4.9 GB into memory
    seen_ids = set()

    for chunk_num, chunk in enumerate(pd.read_csv(summary_path, engine="python", chunksize=2000)):
        if len(candidates) >= max_jobs * 3:
            break
        # Process up to 30 chunks (60K rows) max to be practical
        if chunk_num >= 30:
            break

        for _, row in chunk.iterrows():
            job_link = str(row.get("job_link", ""))
            summary = str(row.get("job_summary", "")) if pd.notna(row.get("job_summary")) else ""

            job_id = job_link.split("/")[-1] if "/" in job_link else str(row.name)
            if job_id in seen_ids:
                continue

            title = _clean_title(_extract_title_from_summary_improved(summary))
            if not title or not _is_valid_title(title):
                title = _clean_title(_extract_title_from_url(job_link))
            if not title or not _is_valid_title(title):
                continue

            if _is_junk_job(title, summary):
                continue

            skills = skills_map.get(job_link, "")
            score = _score_job_quality(title, summary)
            seen_ids.add(job_id)

            parts = [f"Title: {title}"]
            if summary:
                parts.append(f"Description: {summary}")
            if skills:
                parts.append(f"Skills: {skills}")

            candidates.append({
                "score": score,
                "job": {
                    "id": job_id,
                    "title": title,
                    "company": "",
                    "location": "",
                    "text": "\n".join(parts),
                }
            })

    # Sort by quality score desc, take top max_jobs
    candidates.sort(key=lambda x: x["score"], reverse=True)
    jobs = [c["job"] for c in candidates[:max_jobs]]

    # Log stats
    tech_count = sum(1 for j in jobs if any(kw in (j["title"] + j["text"]).lower()
                                           for kw in _TECH_KEYWORDS))
    logger.info("Loaded & filtered %d quality jobs from %d candidates (tech: %d, max_jobs=%d)",
                len(jobs), len(candidates), tech_count, max_jobs)
    if jobs:
        sample_titles = [j["title"][:50] for j in jobs[:5]]
        logger.info("Top job titles: %s", sample_titles)
    return jobs


def _load_from_listings_csv(csv_path: str, max_jobs: int) -> list[dict]:
    jobs_df = pd.read_csv(csv_path, nrows=max_jobs)
    jobs = []
    for _, row in jobs_df.iterrows():
        job_link = row.get("job_link", "")
        job_title = row.get("job_title", "")
        company = row.get("company", "")
        location = row.get("job_location", "")
        job_type = row.get("job_type", "")
        job_level = row.get("job_level", "")

        parts = [f"Title: {job_title}"]
        if pd.notna(company) and company:
            parts.append(f"Company: {company}")
        if pd.notna(location) and location:
            parts.append(f"Location: {location}")
        if pd.notna(job_type) and job_type:
            parts.append(f"Type: {job_type}")
        if pd.notna(job_level) and job_level:
            parts.append(f"Level: {job_level}")

        job_text = "\n".join(parts)

        jobs.append({
            "id": job_link.split("/")[-1] if pd.notna(job_link) else str(row.name),
            "title": job_title,
            "company": company if pd.notna(company) else "",
            "location": location if pd.notna(location) else "",
            "text": job_text,
        })

    logger.info("Loaded %d jobs from listings CSV (fallback)", len(jobs))
    return jobs


def build_index(jobs: list[dict], save: bool = True) -> FAISSStore:
    texts = [j["text"] for j in jobs]
    logger.info("Embedding %d job descriptions...", len(texts))
    vectors = embed_documents(texts)

    dim = len(vectors[0])
    store = FAISSStore(dim)
    store.add(vectors, jobs)
    logger.info("FAISS index built with %d vectors (dim=%d)", len(jobs), dim)

    if save:
        os.makedirs(settings.VECTORSTORE_DIR, exist_ok=True)
        store.save(settings.FAISS_INDEX_PATH, settings.FAISS_METADATA_PATH)
        logger.info("Index saved to %s", settings.FAISS_INDEX_PATH)

    return store


def load_index() -> FAISSStore:
    if not os.path.exists(settings.FAISS_INDEX_PATH):
        logger.info("No saved index found. Building from CSV...")
        jobs = load_jobs_from_csv()
        return build_index(jobs, save=True)

    store = FAISSStore.load(settings.FAISS_INDEX_PATH, settings.FAISS_METADATA_PATH)
    logger.info("Loaded FAISS index with %d vectors", store.index.ntotal)
    return store


SIMILARITY_THRESHOLD = 0.30


def search_jobs(query: str, store: FAISSStore, top_k: Optional[int] = None) -> list[dict]:
    if top_k is None:
        top_k = settings.TOP_K_JOBS
    query_vec = embed_text(query)
    results = store.search(query_vec, top_k=top_k)
    # Convert L2 distance to cosine similarity (vectors are normalized)
    for r in results:
        l2 = r.get("score", 0)
        r["cosine_similarity"] = 1.0 - (l2 * l2) / 2.0
        # Replace raw L2 with similarity for downstream use
        r["score"] = max(0.0, min(1.0, r["cosine_similarity"]))
    # Filter by threshold
    filtered = [r for r in results if r["score"] >= SIMILARITY_THRESHOLD]
    skipped = len(results) - len(filtered)
    if skipped:
        logger.info("Filtered out %d low-similarity results (threshold=%.2f)", skipped, SIMILARITY_THRESHOLD)
    logger.info("Search returned %d results for query", len(filtered))
    return filtered


def embed_documents(texts: list[str]) -> list[list[float]]:
    from src.search.embed import embed_documents as _embed_docs
    return _embed_docs(texts)
