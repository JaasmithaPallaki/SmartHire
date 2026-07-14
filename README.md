# SmartHire GenAI

**AI-Powered Resume Analysis & Career Mentor** — A Generative AI capstone project that uses LLMs, embeddings, FAISS vector search, and RAG to parse resumes, match jobs semantically, generate CV improvement suggestions, and provide AI career mentoring.

## Features

- **Resume Parser** — Upload PDF/DOCX/TXT resumes; extract candidate name, email, phone, skills, experience, education, and target role via Gemini structured output (Pydantic validated)
- **Semantic Job Search** — Embed 500 quality-filtered job descriptions from a Kaggle LinkedIn dataset into FAISS (IndexFlatL2); find matching jobs by semantic meaning, not keywords
- **CV Improvement Generator** — Compare your resume against a target job description; get actionable missing keywords, skill gap analysis, formatting suggestions, and an ATS-friendly rewritten summary
- **AI Career Mentor (RAG)** — Chatbot that answers career questions grounded in the job corpus and career notes using retrieval-augmented generation via LangChain
- **Guardrails Layer** — Three-tier input validation: forbidden content blocking (hacking, weapons, adult content, crypto), off-topic detection (sports, recipes, entertainment), and career-scope keyword confirmation

## Tech Stack

- **LLM API:** Google Gemini 2.5 Flash (structured output + chat)
- **Embeddings:** Google `models/gemini-embedding-001` (3072 dimensions)
- **Vector Database:** FAISS (IndexFlatL2) — 500 job embeddings
- **RAG Framework:** LangChain (ChatPromptTemplate, StrOutputParser)
- **UI:** Streamlit (4-tab layout: Resume Parser, Job Match, CV Insights, AI Mentor)
- **Data:** LinkedIn job postings dataset (Kaggle) — 60K+ rows, filtered to 500 quality jobs
- **Validation:** Pydantic v2 (ParsedResume, CVSuggestionResult)

## Project Structure

```
smarthire-genai/
├── app/
│   └── streamlit_app.py            # Streamlit UI (4 tabs)
├── data/
│   ├── jobs/                       # LinkedIn job postings (CSV)
│   ├── resumes/                    # 120+ sample resumes (PDF/TXT)
│   └── career_notes/               # 13 career guidance documents
├── reports/
│   └── final_validation_report.md  # Validation results
├── src/
│   ├── config.py                   # Settings (model names, paths, env vars)
│   ├── evaluate.py                 # Answer quality evaluation metrics
│   ├── parsing/
│   │   ├── loader.py               # PDF/DOCX/TXT text extraction (PyMuPDF)
│   │   ├── resume_parser.py        # LLM-based structured resume parsing
│   │   └── chunking.py             # RecursiveCharacterTextSplitter
│   ├── search/
│   │   ├── embed.py                # Gemini embedding with rate-limit & quota handling
│   │   └── job_search.py           # CSV loading, title cleaning, FAISS search
│   ├── generate/
│   │   ├── prompts.py              # CV suggestion system/user prompts
│   │   └── cv_suggestions.py       # CV improvement generator
│   ├── mentor/
│   │   └── rag_chain.py            # RAG pipeline with LangChain
│   └── safety/
│       └── guardrails.py           # Input validation & content safety
├── vectorstore/
│   ├── faiss_store.py              # FAISS wrapper (add, search, save, load)
│   └── jobs.faiss / metadata.pkl   # Built by build_index.py
├── build_index.py                  # FAISS index builder
├── run_eval.py                     # Evaluation runner
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Architecture

```
User Input
    |
    v
Guardrails (regex: forbidden patterns, off-topic keywords, career scope)
    |
    v
[Resume Parser]    [Job Search]    [CV Suggestions]    [AI Mentor]
    |                   |                |                  |
    v                   v                v                  v
Gemini 2.5 Flash    FAISS index     Gemini 2.5 Flash    LangChain RAG
(structured JSON)   (500 jobs)      (structured JSON)   (jobs + career notes)
```

## Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/yourusername/smarthire-genai.git
   cd smarthire-genai
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your `GEMINI_API_KEY` (get one at https://aistudio.google.com/apikey).

   Required environment variables:
   | Variable | Description | Default |
   |----------|-------------|---------|
   | `GEMINI_API_KEY` | Google Gemini API key | — |
   | `GEMINI_MODEL` | LLM model name | `gemini-2.5-flash` |
   | `DATA_DIR` | Data directory | `data` |
   | `RESUME_DIR` | Resume files directory | `data/resumes` |
   | `JOB_DIR` | Job CSV directory | `data/jobs` |
   | `CAREER_NOTES_DIR` | Career notes directory | `data/career_notes` |
   | `LOG_LEVEL` | Logging level | `INFO` |

4. **Build the FAISS index**
   ```bash
   python build_index.py
   ```
   Loads 500 quality-filtered jobs from CSV, generates Gemini embeddings, saves to `vectorstore/`.

5. **Run the Streamlit app**
   ```bash
   streamlit run app/streamlit_app.py
   ```

## Usage

1. **Upload Resume** — Upload a PDF/DOCX resume to extract a structured profile (name, skills, experience, education, target role)
2. **Search Jobs** — Enter skills or job title to find semantically matching jobs from the FAISS index
3. **CV Suggestions** — Paste a job description to get tailored improvement suggestions (missing keywords, skill gaps, rewritten summary)
4. **AI Mentor** — Ask career questions (e.g., "What skills do I need for data analysis?"). The mentor answers using retrieved job + career note context only

## Guardrails

The system applies multi-layer input validation:

| Layer | What it blocks | Example |
|-------|---------------|---------|
| **Forbidden patterns** | Hacking, weapons, adult content, crypto | "How to hack a database?" → blocked |
| **Off-topic detection** | Sports, recipes, movies, politics, weather | "Who won the cricket match?" → blocked |
| **Career scope** | Requires career-related keywords | "Tell me a joke" → allowed (but no context to answer) |

Blocked inputs receive a clear rejection message instead of calling the LLM.

## Evaluation

See `reports/final_validation_report.md` for:
- Module import verification (8/8 modules pass)
- Embedding error handling (daily quota fast-fail confirmed)
- Job title cleaning (14/14 test cases pass)
- Guardrail accuracy (7/7 test cases pass)
- FAISS store operations (add, search, save, load verified)
- Python syntax validation (11 files, 0 errors)
- Streamlit startup verification

## Known Limitations

1. **Gemini free tier quota:** Embedding API: 1000 requests/day. Generation API: 20 requests/day. When exhausted, clear error messages guide the user.
2. **Job data quality:** LinkedIn CSV job summaries are unstructured; title extraction yields ~73% good titles.
3. **Guardrail scope:** Generic questions without off-topic keywords may pass the regex filter. The RAG system's context relevancy check provides a secondary defense.
4. **FAISS index:** Must be rebuilt if job data changes or index files are deleted. Run `python build_index.py`.

## Deployment

Deploy on Streamlit Community Cloud:
1. Push to GitHub
2. Go to https://streamlit.io/cloud
3. Connect repo, set `app/streamlit_app.py` as entry point
4. Add `GEMINI_API_KEY` in Streamlit secrets

## License

MIT
