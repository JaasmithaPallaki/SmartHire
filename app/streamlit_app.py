import os
import sys
import tempfile
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

st.set_page_config(
    page_title="SmartHire GenAI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.config import settings
from src.safety.guardrails import guardrail_check
from src.parsing.loader import load_text
from src.parsing.resume_parser import parse_resume_text, ParsedResume
from src.search.job_search import load_index, search_jobs
from src.generate.cv_suggestions import get_cv_suggestions
from src.mentor.rag_chain import career_mentor

logging.basicConfig(level=settings.LOG_LEVEL)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    * { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }

    .stApp {
        background: #0a0e1a;
    }

    .stApp > header { background: transparent !important; }

    .gradient-header {
        background: linear-gradient(135deg, #0a0e1a 0%, #1a1f35 50%, #0d1525 100%);
        border-bottom: 1px solid rgba(0, 180, 216, 0.15);
        padding: 2rem 0 1.5rem 0;
        margin: -4rem -4rem 1.5rem -4rem;
        position: relative;
        overflow: hidden;
    }

    .gradient-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, rgba(0, 180, 216, 0.06) 0%, transparent 50%),
                    radial-gradient(circle at 70% 50%, rgba(114, 9, 183, 0.04) 0%, transparent 50%);
        animation: aurora 8s ease-in-out infinite;
    }

    @keyframes aurora {
        0%, 100% { transform: translate(0, 0); }
        50% { transform: translate(-2%, 2%); }
    }

    .header-content {
        position: relative;
        z-index: 1;
        text-align: center;
    }

    .header-content h1 {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00b4d8 0%, #90e0ef 40%, #00b4d8 70%, #7209b7 100%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shimmer 4s linear infinite;
        margin-bottom: 0.3rem;
        letter-spacing: -1px;
    }

    @keyframes shimmer {
        to { background-position: 200% center; }
    }

    .header-content p {
        color: rgba(144, 224, 239, 0.7);
        font-size: 1.1rem;
        font-weight: 400;
        letter-spacing: 1px;
    }

    .card {
        background: linear-gradient(145deg, rgba(26, 31, 53, 0.8), rgba(13, 21, 37, 0.9));
        backdrop-filter: blur(20px);
        border: 1px solid rgba(0, 180, 216, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
    }

    .card:hover {
        border-color: rgba(0, 180, 216, 0.25);
        box-shadow: 0 8px 32px rgba(0, 180, 216, 0.06);
    }

    .card-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }

    .card-header h3 {
        font-size: 1rem;
        font-weight: 600;
        color: #e0e6f0;
        margin: 0;
    }

    .match-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.75rem;
        border-radius: 100px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .match-high { background: rgba(0, 200, 83, 0.15); color: #69f0ae; border: 1px solid rgba(0, 200, 83, 0.3); }
    .match-medium { background: rgba(255, 193, 7, 0.15); color: #ffd54f; border: 1px solid rgba(255, 193, 7, 0.3); }
    .match-low { background: rgba(255, 82, 82, 0.15); color: #ff8a80; border: 1px solid rgba(255, 82, 82, 0.3); }

    .skill-chip {
        display: inline-block;
        background: rgba(0, 180, 216, 0.1);
        border: 1px solid rgba(0, 180, 216, 0.2);
        border-radius: 100px;
        padding: 0.2rem 0.8rem;
        font-size: 0.8rem;
        color: #90e0ef;
        margin: 0.2rem;
    }

    .stat-card {
        background: linear-gradient(135deg, rgba(0, 180, 216, 0.08), rgba(114, 9, 183, 0.04));
        border: 1px solid rgba(0, 180, 216, 0.08);
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        transition: all 0.3s ease;
    }

    .stat-card:hover {
        border-color: rgba(0, 180, 216, 0.2);
        transform: translateY(-2px);
    }

    .stat-card .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00b4d8, #90e0ef);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .stat-card .stat-label {
        font-size: 0.75rem;
        color: rgba(144, 224, 239, 0.5);
        margin-top: 0.25rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: rgba(26, 31, 53, 0.5);
        border-radius: 12px;
        padding: 4px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1rem;
        color: rgba(255, 255, 255, 0.5);
        font-weight: 500;
        font-size: 0.85rem;
        transition: all 0.2s ease;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0, 180, 216, 0.2), rgba(114, 9, 183, 0.1)) !important;
        color: #90e0ef !important;
        box-shadow: 0 4px 16px rgba(0, 180, 216, 0.1);
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: #e0e6f0;
    }

    .chat-msg {
        animation: fadeIn 0.3s ease;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    div[data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
        padding: 0.5rem 0 !important;
    }

    div[data-testid="stChatMessageContent"] {
        border-radius: 12px !important;
        padding: 0.75rem 1rem !important;
        font-size: 0.9rem !important;
        line-height: 1.6 !important;
    }

    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatar"]:nth-child(1)) div[data-testid="stChatMessageContent"] {
        background: linear-gradient(135deg, rgba(0, 180, 216, 0.08), rgba(114, 9, 183, 0.04)) !important;
        border: 1px solid rgba(0, 180, 216, 0.1) !important;
        color: #c8d6e5 !important;
    }

    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatar"]:nth-child(2)) div[data-testid="stChatMessageContent"] {
        background: linear-gradient(135deg, rgba(0, 180, 216, 0.15), rgba(114, 9, 183, 0.08)) !important;
        border: 1px solid rgba(0, 180, 216, 0.2) !important;
    }

    .sidebar-section {
        padding: 0.5rem 0;
    }

    .sidebar-section .feature-list {
        list-style: none;
        padding: 0;
        margin: 1rem 0;
    }

    .sidebar-section .feature-list li {
        padding: 0.5rem 0;
        color: rgba(200, 214, 229, 0.7);
        font-size: 0.85rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .sidebar-section .feature-list li::before {
        content: ">";
        color: #00b4d8;
        font-weight: 700;
    }

    .stButton > button {
        background: linear-gradient(135deg, #00b4d8, #0098b5) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 20px rgba(0, 180, 216, 0.3) !important;
    }

    .stButton > button:active {
        transform: translateY(0) !important;
    }

    div.stTextInput > div > div > input,
    div.stTextArea > div > div > textarea {
        background: rgba(26, 31, 53, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 8px !important;
        color: #e0e6f0 !important;
        font-size: 0.9rem !important;
    }

    div.stTextInput > div > div > input:focus,
    div.stTextArea > div > div > textarea:focus {
        border-color: rgba(0, 180, 216, 0.4) !important;
        box-shadow: 0 0 0 2px rgba(0, 180, 216, 0.1) !important;
    }

    div[data-testid="stFileUploader"] {
        background: rgba(26, 31, 53, 0.5) !important;
        border: 2px dashed rgba(0, 180, 216, 0.2) !important;
        border-radius: 12px !important;
        padding: 1.5rem !important;
        transition: all 0.3s ease !important;
    }

    div[data-testid="stFileUploader"]:hover {
        border-color: rgba(0, 180, 216, 0.4) !important;
        background: rgba(26, 31, 53, 0.7) !important;
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00b4d8, #7209b7) !important;
    }

    .profile-field {
        margin-bottom: 0.75rem;
    }

    .profile-field .field-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: rgba(144, 224, 239, 0.5);
        margin-bottom: 0.2rem;
    }

    .profile-field .field-value {
        color: #e0e6f0;
        font-weight: 500;
    }

    .suggestion-card {
        background: rgba(0, 180, 216, 0.04);
        border-left: 3px solid #00b4d8;
        border-radius: 0 8px 8px 0;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
        color: #c8d6e5;
    }

    .stAlert {
        background: rgba(0, 180, 216, 0.06) !important;
        border: 1px solid rgba(0, 180, 216, 0.15) !important;
        border-radius: 8px !important;
        color: #90e0ef !important;
    }

    .stAlert [data-testid="stAlertContainer"] p {
        color: #90e0ef !important;
    }

    footer { display: none !important; }

    .tab-content {
        padding-top: 1rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown("""
<div class="gradient-header">
    <div class="header-content">
        <h1>SmartHire GenAI</h1>
        <p>Resume Analysis and Career Intelligence Platform</p>
    </div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=80)
    st.markdown("""
    <div style="text-align:center; padding: 0.5rem 0 0.5rem 0;">
        <h3 style="color:#e0e6f0; margin:0; font-weight:700;">SmartHire GenAI</h3>
        <p style="color:rgba(144,224,239,0.5); font-size:0.75rem; margin:0.2rem 0 0 0;">
            Resume Matching and Career Intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div class="sidebar-section">
        <h4 style="color:#90e0ef; font-size:0.9rem; font-weight:600; margin-bottom:0.75rem;">
            What You Can Do
        </h4>
        <ul class="feature-list">
            <li>Upload a resume and get a structured profile</li>
            <li>Find matching jobs using semantic search</li>
            <li>Get suggestions to improve your CV</li>
            <li>Ask career questions to the AI Mentor</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div style="font-size:0.8rem; color:rgba(200,214,229,0.4); line-height:1.6;">
        <strong style="color:rgba(144,224,239,0.6);">How to use:</strong><br>
        1. Upload your resume (PDF or DOCX)<br>
        2. View your parsed profile<br>
        3. Search for matching jobs<br>
        4. Get CV improvement tips<br>
        5. Chat with the AI Career Mentor
    </div>
    """, unsafe_allow_html=True)

    st.divider()


if "parsed_resume" not in st.session_state:
    st.session_state.parsed_resume = None
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "mentor_messages" not in st.session_state:
    st.session_state.mentor_messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I am your AI Career Mentor. I can help you with:\n\n"
                "- **Job matching** - Find roles that fit your profile\n"
                "- **Career guidance** - Skill roadmaps, industry insights\n"
                "- **Resume tips** - How to improve your CV\n\n"
                "Upload your resume or ask me anything about careers."
            ),
        }
    ]

tab1, tab2, tab3, tab4 = st.tabs([
    " Resume Parser",
    " Job Match",
    " CV Insights",
    " AI Mentor",
])

with tab1:
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.markdown('<div class="card"><div class="card-header"><h3>Upload Your Resume</h3></div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload PDF or DOCX",
            type=["pdf", "docx"],
            key="resume_upload",
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            with st.spinner("Parsing resume..."):
                ext = os.path.splitext(uploaded_file.name)[1].lower()
                temp_path = os.path.join(tempfile.gettempdir(), uploaded_file.name)
                os.makedirs(tempfile.gettempdir(), exist_ok=True)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                try:
                    resume_text = load_text(temp_path)
                    st.session_state.resume_text = resume_text
                    parsed = parse_resume_text(resume_text)
                    st.session_state.parsed_resume = parsed
                    st.success("Resume parsed successfully!")
                except Exception as e:
                    st.error(f"Failed to parse resume: {e}")
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
        st.markdown('</div>', unsafe_allow_html=True)

        if st.session_state.parsed_resume:
            st.markdown('<div class="card"><div class="card-header"><h3>Profile Summary</h3></div>', unsafe_allow_html=True)
            p = st.session_state.parsed_resume
            stats_cols = st.columns(4)
            stats_cols[0].markdown(f'<div class="stat-card"><div class="stat-value">{len(p.skills)}</div><div class="stat-label">Skills</div></div>', unsafe_allow_html=True)
            stats_cols[1].markdown(f'<div class="stat-card"><div class="stat-value">{len(p.experience)}</div><div class="stat-label">Experience</div></div>', unsafe_allow_html=True)
            stats_cols[2].markdown(f'<div class="stat-card"><div class="stat-value">{len(p.education)}</div><div class="stat-label">Education</div></div>', unsafe_allow_html=True)
            stats_cols[3].markdown(f'<div class="stat-card"><div class="stat-value">{"Detected" if p.target_role else "Not set"}</div><div class="stat-label">Target Role</div></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card"><div class="card-header"><h3>Parsed Profile</h3></div>', unsafe_allow_html=True)
        parsed = st.session_state.parsed_resume
        if parsed:
            st.markdown(f'<div class="profile-field"><div class="field-label">Full Name</div><div class="field-value">{parsed.candidate_name or "N/A"}</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="profile-field"><div class="field-label">Email</div><div class="field-value">{parsed.email or "N/A"}</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="profile-field"><div class="field-label">Phone</div><div class="field-value">{parsed.phone or "N/A"}</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="profile-field"><div class="field-label">Target Role</div><div class="field-value">{parsed.target_role or "Not specified"}</div></div>', unsafe_allow_html=True)

            if parsed.skills:
                st.markdown('<div class="profile-field" style="margin-top:0.75rem;"><div class="field-label">Skills</div></div>', unsafe_allow_html=True)
                skills_html = "".join(f'<span class="skill-chip">{s}</span>' for s in parsed.skills[:12])
                st.markdown(f'<div>{skills_html}</div>', unsafe_allow_html=True)
                if len(parsed.skills) > 12:
                    st.caption(f"+{len(parsed.skills) - 12} more")

            if parsed.experience:
                with st.expander(f"Experience ({len(parsed.experience)} entries)"):
                    for exp in parsed.experience:
                        st.markdown(f'<div class="suggestion-card">{exp}</div>', unsafe_allow_html=True)

            if parsed.education:
                with st.expander(f"Education ({len(parsed.education)} entries)"):
                    for edu in parsed.education:
                        st.markdown(f'<div class="suggestion-card">{edu}</div>', unsafe_allow_html=True)
        else:
            st.info("Upload a resume to see your parsed profile.")
        st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="card"><div class="card-header"><h3>Semantic Job Search</h3></div>', unsafe_allow_html=True)

    _parsed = st.session_state.parsed_resume
    default_query = (
        (_parsed.candidate_name or "") + " " + ", ".join(_parsed.skills[:5])
        if _parsed and _parsed.skills else ""
    )

    col_q, col_k, col_b = st.columns([3, 1, 1])
    with col_q:
        job_query = st.text_input(
            "Search query",
            value=default_query,
            key="job_query",
            placeholder="e.g. Python developer, data science, machine learning...",
            label_visibility="collapsed",
        )
    with col_k:
        top_k = st.number_input("Results", min_value=1, max_value=20, value=5, key="top_k", label_visibility="collapsed")
    with col_b:
        st.write("")
        search_clicked = st.button("Search Jobs", type="primary", key="search_btn", use_container_width=True)

    if search_clicked:
        if not job_query.strip():
            st.warning("Please enter a search query.")
        else:
            safe, msg = guardrail_check(job_query)
            if not safe:
                st.error(msg)
            else:
                with st.spinner("Searching jobs..."):
                    try:
                        store = load_index()
                        results = search_jobs(job_query, store, top_k=top_k)
                        if results:
                            max_score = max(r.get("score", 0) for r in results) if results else 1
                            st.success(f"Found {len(results)} matching jobs")
                            for i, job in enumerate(results, 1):
                                score = job.get("score", 0)
                                pct = max(0, min(100, int((score / max(1, max_score)) * 100))) if max_score > 0 else 0
                                if pct >= 70:
                                    badge_class = "match-high"
                                    badge_text = f"{pct}% Match"
                                elif pct >= 40:
                                    badge_class = "match-medium"
                                    badge_text = f"{pct}% Match"
                                else:
                                    badge_class = "match-low"
                                    badge_text = f"{pct}% Match"

                                st.markdown(f"""
                                <div class="card" style="margin-bottom:0.75rem;">
                                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
                                        <div>
                                            <strong style="color:#e0e6f0; font-size:1rem;">{i}. {job.get('title', 'N/A')}</strong>
                                        </div>
                                        <span class="match-badge {badge_class}">{badge_text}</span>
                                    </div>
                                    <div style="display:flex; gap:1.5rem; font-size:0.85rem; color:rgba(200,214,229,0.6);">
                                        <span>{job.get('company', 'Unknown')}</span>
                                        <span>{job.get('location', 'Remote')}</span>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.warning("No matching jobs found. Try a different search.")
                    except Exception as e:
                        st.error(f"Search failed: {e}")
    st.markdown('</div>', unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="card"><div class="card-header"><h3>CV Improvement Suggestions</h3></div>', unsafe_allow_html=True)

    has_resume = bool(st.session_state.resume_text)

    if not has_resume:
        st.info("Upload a resume in the Parser tab first.")
    else:
        _p = st.session_state.parsed_resume
        if _p and _p.target_role:
            st.markdown(f'<div class="suggestion-card" style="margin-bottom:1rem;">Target role detected: <strong>{_p.target_role}</strong>. Paste a job description below for tailored suggestions.</div>', unsafe_allow_html=True)
        else:
            st.info("Paste a job description below to get tailored improvement suggestions.")

        improvement_job_desc = st.text_area(
            "Job Description",
            placeholder="Paste the full job description you want to tailor your resume for...",
            height=180,
            key="improvement_jd",
            label_visibility="collapsed",
        )

        if st.button("Generate Suggestions", type="primary", key="improve_btn", use_container_width=True):
            if not improvement_job_desc.strip():
                st.warning("Please paste a job description.")
            else:
                with st.spinner("Analyzing resume against job description..."):
                    try:
                        suggestions = get_cv_suggestions(
                            st.session_state.resume_text,
                            improvement_job_desc,
                        )

                        col_a, col_b = st.columns(2)

                        with col_a:
                            if suggestions.missing_keywords:
                                st.markdown("**Missing Keywords**")
                                for kw in suggestions.missing_keywords:
                                    st.markdown(f'<div class="suggestion-card">{kw}</div>', unsafe_allow_html=True)

                            if suggestions.skill_gaps:
                                st.markdown("**Skill Gaps**")
                                for sg in suggestions.skill_gaps:
                                    st.markdown(f'<div class="suggestion-card">{sg}</div>', unsafe_allow_html=True)

                        with col_b:
                            if suggestions.formatting_suggestions:
                                st.markdown("**Formatting Suggestions**")
                                for fs in suggestions.formatting_suggestions:
                                    st.markdown(f'<div class="suggestion-card">{fs}</div>', unsafe_allow_html=True)

                            if suggestions.experience_alignment:
                                st.markdown("**Experience Alignment**")
                                st.markdown(f'<div class="suggestion-card">{suggestions.experience_alignment}</div>', unsafe_allow_html=True)

                        if suggestions.rewritten_summary:
                            st.markdown("**Rewritten Summary**")
                            st.success(suggestions.rewritten_summary)

                        if suggestions.summary:
                            st.divider()
                            st.markdown("**Overall Assessment**")
                            st.markdown(f'<div class="suggestion-card">{suggestions.summary}</div>', unsafe_allow_html=True)

                    except Exception as e:
                        st.error(f"Failed to generate suggestions: {e}")
    st.markdown('</div>', unsafe_allow_html=True)

with tab4:
    st.markdown("""
    <div class="card" style="margin-bottom:0;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div class="card-header" style="margin:0; border:none; padding:0;">
                <h3 style="margin:0;">AI Career Mentor</h3>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    mentor_col1, mentor_col2 = st.columns([6, 1])
    with mentor_col2:
        if st.button("Clear Chat", key="clear_chat", use_container_width=True):
            st.session_state.mentor_messages = [
                {
                    "role": "assistant",
                    "content": "Chat cleared. Ask me anything about your career!",
                }
            ]


    chat_container = st.container(height=420)
    with chat_container:
        for msg in st.session_state.mentor_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a career question..."):
        safe, guard_msg = guardrail_check(prompt)
        if not safe:
            st.session_state.mentor_messages.append(
                {"role": "assistant", "content": guard_msg}
            )
            with chat_container:
                with st.chat_message("assistant"):
                    st.markdown(guard_msg)
        else:
            st.session_state.mentor_messages.append(
                {"role": "user", "content": prompt}
            )
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(prompt)

            with chat_container:
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            result = career_mentor(prompt)
                            answer = result["answer"]
                            st.markdown(answer)

                            if result.get("top_matches"):
                                with st.expander("Referenced Jobs"):
                                    for j in result["top_matches"]:
                                        st.markdown(f"* **{j.get('title', 'N/A')}** at {j.get('company', 'N/A')} ({j.get('location', 'N/A')})")

                            st.session_state.mentor_messages.append(
                                {"role": "assistant", "content": answer}
                            )
                        except Exception as e:
                            err_msg = f"Sorry, I encountered an error: {e}"
                            st.markdown(err_msg)
                            st.session_state.mentor_messages.append(
                                {"role": "assistant", "content": err_msg}
                            )
