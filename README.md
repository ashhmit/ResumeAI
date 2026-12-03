# ResumeAI — Resume-to-Job Match Analyzer

ResumeAI is a Streamlit application that compares a text-based PDF resume with a pasted job description. It provides evidence-led skill matching, keyword coverage, prioritized improvement suggestions, a deterministic compatibility estimate, and conservative resume wording improvements.

## What changed in this upgrade

- Reduced false-positive skill detection by removing ambiguous short aliases such as `go`, `py`, and `ts` from automatic matching. The R language is only detected when written as `R programming` or `R language`.
- Added common API requirements such as REST API, GraphQL, and gRPC.
- Kept related technologies as **partial matches**, never as exact equivalents. For example, MySQL does not count as PostgreSQL.
- Weighted skill and keyword coverage by job-description importance (high, medium, low).
- Added evidence, explanations, and recommended actions to the skill and keyword results.
- Added soft-skill keyword evidence instead of silently omitting soft skills that were found.
- Made experience scoring neutral when the job description does not state a minimum experience requirement, so freshers are not automatically assigned zero for that component.
- Made education scoring neutral when the job description does not specify an education requirement.
- Removed fabricated example achievements and metrics from deterministic improvement suggestions.
- Made deterministic rewrites conservative: they do not append technologies, years, percentages, or outcomes that were not present in the original content.
- Added validation to reject AI rewrites that introduce new numeric claims or cannot be tied to a source passage.
- Replaced the dark, card-heavy styling with a clean light interface, simple section dividers, restrained blue accents, and less decoration.
- Kept the existing upload → analyze → results workflow and backward-compatible result keys.

## Features

### 1. Resume parsing
Extracts text and detects contact information, sections, skills, experience, projects, education, certifications, and achievements using deterministic rules and a curated skill taxonomy.

### 2. Skill gap analysis
Classifies job requirements as:
- Matching — direct skill evidence is found.
- Partial — a related technology is present, but it is not treated as equivalent.
- Missing — no supporting evidence is found.

Each classification includes job-description context, resume evidence where available, importance, explanation, and a recommended next step.

### 3. Keyword optimization
Checks job-description terms against the resume using token-bounded canonical terms and known aliases. Results include found, related, and missing terms, importance, occurrence count, evidence, and recommendations. It discourages keyword stuffing and only recommends adding a term when the candidate genuinely has that skill.

### 4. Improvement suggestions
Identifies missing high-priority requirements, weak bullet wording, absent sections, and incomplete contact/education details. Suggestions are evidence-led and do not invent achievements or metrics.

### 5. Compatibility score
Uses deterministic Python calculations with the following weights:

| Category | Weight |
|---|---:|
| Technical skills match | 30% |
| Job-description keyword coverage | 20% |
| Experience relevance | 20% |
| Project relevance | 15% |
| Education match | 5% |
| Resume structure and formatting heuristics | 10% |
| **Total** | **100%** |

Skill and keyword coverage give greater weight to explicitly high-priority requirements. When no education or minimum-experience requirement is stated, the corresponding component uses a neutral baseline rather than inventing a requirement.

This is an estimated resume-to-job compatibility indicator. It is not a real employer ATS score and is not a probability of getting shortlisted.

### 6. Resume rewriting
The deterministic fallback makes only conservative wording/punctuation changes. If a Groq API key is configured, an optional LLM rewrite is attempted; numeric claims that were not present in the original source passage are rejected. Review every suggested rewrite before using it.

## Tech stack

- Python 3.10+
- Streamlit
- LangChain + Groq (optional AI-assisted rewriting)
- Pydantic v2
- pypdf
- Plotly
- python-dotenv

## Setup — Windows PowerShell

Run commands from the project folder (the folder containing `app.py`).

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Groq API key to `.env` if you want optional AI-assisted rewriting:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Run:

```powershell
python -m streamlit run app.py
```

If PowerShell reports that `Activate.ps1` cannot be found, check the actual environment folder name. If you created `venv` rather than `.venv`, use:

```powershell
.\venv\Scripts\Activate.ps1
```

If script execution is blocked by PowerShell policy, use this temporary process-scoped setting in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Current limitations

- PDF text extraction is based on `pypdf`. Image-only/scanned PDFs require OCR, which is not included.
- Resume section and experience parsing use heuristics. Unusual layouts can still be misclassified; always verify extracted evidence.
- The skill taxonomy is finite. A new or niche technology may not be detected until it is added to the taxonomy.
- Keyword coverage is a transparent heuristic, not a replica of a commercial ATS parser.
- Resume formatting checks use extracted text and cannot fully inspect visual layout, columns, fonts, or graphics.
- AI rewrite availability depends on the configured Groq model, API access, and rate limits.

## Project structure

```text
ats-resume-analyzer/
├── app.py
├── analyzer.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── tests/
    └── test_analyzer.py
```
