# AI Resume-Based Interview Simulator

Task 03 — Teerop (SMC-Private) Limited AI & ML Internship Program (2026)

An AI-powered interview simulator that reads an uploaded resume, generates
10 personalized interview questions with Groq LLMs, runs a timed
MCQ / open-response interview, evaluates the candidate's answers, and shows
a full performance dashboard (score, strengths, weaknesses, recommendations).

## Features

- Resume upload (PDF or TXT), parsed with `pdfplumber` (falls back to `PyPDF2`)
- **Two independent Groq LLM pipelines**, as required by the spec:
  - **Question Generator** — detects domain, extracts skills & projects,
    generates exactly 10 personalized questions (mix of MCQ + open response)
  - **Evaluator** — scores each answer, tallies correct/incorrect, produces
    an overall score, performance rating, strengths, weaknesses, and
    recommendations
- Interview UI with a live timer, progress bar, question counter, and
  per-question navigation dots
- Performance dashboard with an overall score gauge and a question-by-question
  breakdown
- "Generate 10 More Questions" — starts a new non-repeating round using the
  same parsed resume, avoiding topics already covered
- Session-based state (no database required) — each browser session gets its
  own interview state server-side

## Tech Stack

| Layer      | Tech                          |
|------------|--------------------------------|
| Backend    | Python, Flask                  |
| AI         | Groq API (Llama 3.1)           |
| Parsing    | pdfplumber, PyPDF2              |
| Frontend   | HTML5, CSS3, vanilla JavaScript |

## Project Structure

```
interview_simulator/
├── app.py                  # Flask routes & session/state management
├── groq_client.py          # Groq API pipelines (question gen + evaluation)
├── resume_parser.py        # PDF/TXT resume text extraction
├── requirements.txt
├── .env.example
├── templates/
│   ├── base.html
│   ├── index.html           # Upload page
│   ├── interview.html       # Timed interview UI
│   └── results.html         # Performance dashboard
├── static/
│   ├── css/style.css
│   └── js/                  # (interview logic is inline in interview.html)
├── sample_resume/
│   ├── sample_resume.pdf
│   └── sample_resume.txt
└── uploads/                 # temp storage, files are deleted after parsing
```

## Setup Instructions

1. **Clone / unzip the project**, then move into the folder:
   ```bash
   cd interview_simulator
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Get a free Groq API key** at https://console.groq.com/keys

5. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # then edit .env and paste in your GROQ_API_KEY
   ```

6. **Run the app:**
   ```bash
   python app.py
   ```
   The app runs at `http://127.0.0.1:5000`.

7. **Try it out:** upload `sample_resume/sample_resume.pdf` from the landing
   page to see the full flow without needing your own resume.

## How It Works

1. **Upload** — a resume (PDF/TXT) is uploaded and its text extracted. The
   file is deleted immediately after parsing; only the extracted text is
   kept in memory for the session.
2. **Question Generation** — the extracted text is sent to Groq with a
   system prompt that instructs the model to detect the candidate's domain,
   extract skills/projects, and return exactly 10 structured questions
   (mix of MCQ and open-response) as JSON, each with an `expected_answer`
   used later for grading.
3. **Interview** — the candidate answers all 10 questions in the browser,
   with a running timer, progress bar, and per-question navigation. MCQ
   answers are stored as the selected option index; open answers as free
   text.
4. **Evaluation** — on submit, the question set + candidate answers are sent
   to a second Groq pipeline that scores each answer (0–10), tallies
   correct/incorrect, and produces an overall score, percentage, performance
   rating, strengths, weaknesses, and improvement recommendations.
5. **Dashboard** — results render as a score gauge, stat tiles, a
   strengths/weaknesses/recommendations panel, and a full question-by-question
   breakdown with per-answer feedback.
6. **More Questions** — a new round can be generated from the same resume;
   the app tracks previously-covered topics so the new set doesn't repeat.

## Notes on Design Choices

- **Server-side session store** (`INTERVIEWS` dict in `app.py`, keyed by a
  uuid kept in the signed Flask session cookie) is used instead of a
  database, since the full question set + resume text is too large for a
  cookie-only session and no persistence is required by the spec. For
  production use this would move to Redis or a database.
- **Two-pipeline separation** is enforced at the code level: `groq_client.py`
  exposes `generate_interview_questions()` and `evaluate_interview()` as
  fully independent functions with their own system prompts, matching the
  assignment's Model 1 / Model 2 architecture requirement.

## Known Limitations / Possible Extensions

- No persistent interview history across server restarts (in-memory store)
- No voice-based interview mode (listed as a bonus feature in the spec)
- No PDF export of the results dashboard yet
- Single active interview per browser session

## Demonstration Video

See submission folder for the 3–5 minute walkthrough video covering: resume
upload, question generation, answering the interview, AI evaluation, and the
results dashboard.
