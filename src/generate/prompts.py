CV_SUGGESTION_SYSTEM_PROMPT = """\
You are a senior career coach and resume expert. Your task is to analyse a candidate's
resume against a target job description and provide actionable improvement suggestions.
Be specific, professional, and constructive.
"""

CV_SUGGESTION_USER_PROMPT = """\
## Job Description
{job_description}

## Candidate Resume
{resume_text}

## Instructions
Compare the resume to the job description and produce suggestions in these categories:
1. **Missing Keywords** — important terms from the job description absent in the resume
2. **Skill Gaps** — skills required by the job that the candidate lacks
3. **Experience Alignment** — how well the candidate's experience matches the role
4. **Formatting & Impact** — suggestions to improve layout, bullet points, quantifiable achievements
5. **Summary** — a short overall verdict

5. **Rewritten Summary** — Write a 2-4 sentence professional summary tailored to the target job.
   Make it ATS-friendly, highlight relevant experience, and incorporate keywords from the job description.

Return the analysis as **valid JSON only** with the keys:
- missing_keywords (list of strings)
- skill_gaps (list of strings)
- experience_alignment (string)
- formatting_suggestions (list of strings)
- summary (string)
- rewritten_summary (string)
"""


