"""
groq_client.py
---------------
Wraps two independent Groq LLM pipelines as required by the assignment:

  1. Question Generator  -> analyzes resume text, detects domain/skills/
                             projects, and produces 10 personalized
                             interview questions (JSON).
  2. Answer Evaluator     -> compares candidate answers against the
                             expected answer/topic, scores each response,
                             and produces an overall performance report.

Both pipelines call the Groq Chat Completions API directly via `requests`,
so no extra SDK dependency is required beyond `requests`.
"""

import json
import os
import re
import requests

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
# Any current Groq-hosted Llama model works; override with GROQ_MODEL env var.
DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")


class GroqClientError(Exception):
    """Raised when the Groq API call fails or returns unusable output."""


def _get_api_key():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise GroqClientError(
            "GROQ_API_KEY environment variable is not set. "
            "Create a .env file or export it before running the app."
        )
    return api_key


def _call_groq(messages, temperature=0.4, max_tokens=2048):
    """Low-level call to the Groq chat completion endpoint."""
    headers = {
        "Authorization": f"Bearer {_get_api_key()}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise GroqClientError(f"Groq API request failed: {exc}") from exc

    data = response.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise GroqClientError(f"Unexpected Groq API response shape: {data}") from exc


def _extract_json(raw_text):
    """
    LLMs sometimes wrap JSON in markdown fences or add stray prose.
    This strips fences and pulls out the first {...} or [...] block.
    """
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: find the first balanced JSON object/array in the text.
    match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            raise GroqClientError(f"Could not parse JSON from model output: {exc}\nRaw: {raw_text}")

    raise GroqClientError(f"Model did not return JSON.\nRaw: {raw_text}")


# ---------------------------------------------------------------------------
# Pipeline 1: Interview Question Generator
# ---------------------------------------------------------------------------

QUESTION_GEN_SYSTEM_PROMPT = """You are an expert technical interviewer and resume analyst.
Given the raw text of a candidate's resume, you must:
1. Detect the candidate's primary domain (e.g. "Frontend Development",
   "Data Science", "Backend Engineering", "AI/ML", "Mobile Development", etc.)
2. Extract the candidate's key technical skills (list of strings).
3. Identify notable projects mentioned (list of strings, short titles).
4. Generate EXACTLY 10 personalized interview questions that mix:
   - conceptual/theory questions based on the candidate's listed skills
   - practical/experience questions based on their projects
   - a couple of general behavioral/domain-fit questions
   For each question also produce a short "expected_answer" (2-4 sentences)
   describing what a strong answer would cover, so responses can later be
   graded against it. Also include a "type" field: either "mcq" or "qa".
   For "mcq" questions, include an "options" list of 4 short choices and a
   "correct_option" index (0-based). Use a roughly 40/60 mix of mcq/qa
   questions unless the resume strongly suggests otherwise.

Return ONLY valid JSON (no markdown, no commentary) matching this schema:

{
  "domain": "string",
  "skills": ["string", ...],
  "projects": ["string", ...],
  "questions": [
    {
      "id": 1,
      "type": "mcq" | "qa",
      "question": "string",
      "options": ["string", "string", "string", "string"],   // only for mcq
      "correct_option": 0,                                    // only for mcq
      "expected_answer": "string",
      "topic": "string"
    },
    ... exactly 10 items ...
  ]
}
"""


def generate_interview_questions(resume_text, existing_topics=None):
    """
    Calls the Question Generator pipeline.

    existing_topics: optional list of topics/questions already asked, so a
    follow-up "Generate 10 More Questions" call avoids repeats.
    """
    user_prompt = f"RESUME TEXT:\n\"\"\"\n{resume_text}\n\"\"\"\n\n"
    if existing_topics:
        joined = "; ".join(existing_topics)
        user_prompt += (
            f"IMPORTANT: The candidate already answered questions on these "
            f"topics: {joined}. Generate 10 NEW questions covering different "
            f"angles, skills, or projects than before.\n\n"
        )
    user_prompt += "Generate the interview question set now, following the schema exactly."

    messages = [
        {"role": "system", "content": QUESTION_GEN_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    raw = _call_groq(messages, temperature=0.5, max_tokens=3000)
    data = _extract_json(raw)

    # Basic validation / normalization
    questions = data.get("questions", [])
    if len(questions) != 10:
        # Trim or pad defensively rather than hard-fail the whole request
        questions = questions[:10]
    for i, q in enumerate(questions):
        q["id"] = i + 1
        q.setdefault("type", "qa")
        q.setdefault("topic", data.get("domain", "General"))
    data["questions"] = questions
    return data


# ---------------------------------------------------------------------------
# Pipeline 2: Answer Evaluator
# ---------------------------------------------------------------------------

EVALUATOR_SYSTEM_PROMPT = """You are a strict but fair technical interview evaluator.
You will receive a list of interview questions (with expected answers) and the
candidate's actual answers. For each question, score the candidate's answer
from 0-10 based on correctness, completeness, and relevance compared to the
expected answer. For MCQ questions, score is either 10 (correct option) or 0
(incorrect option) — compare the candidate's selected option index to
correct_option.

Then produce an overall evaluation.

Return ONLY valid JSON (no markdown, no commentary) matching this schema:

{
  "question_results": [
    {
      "id": 1,
      "score": 8,
      "max_score": 10,
      "feedback": "short 1-2 sentence feedback on this specific answer",
      "correct": true
    },
    ...
  ],
  "overall_score": 78,
  "overall_percentage": 78.0,
  "correct_count": 7,
  "incorrect_count": 3,
  "performance_rating": "Excellent" | "Good" | "Average" | "Needs Improvement",
  "strengths": ["string", ...],
  "weaknesses": ["string", ...],
  "recommendations": ["string", ...]
}
"""


def evaluate_interview(questions, answers):
    """
    questions: the list of question dicts (from the generator, includes
               expected_answer / correct_option / type).
    answers:   dict mapping question id (as string or int) -> candidate's
               answer. For MCQ this is the selected option index (int).
               For QA this is free text.
    """
    qa_pairs = []
    for q in questions:
        qid = q["id"]
        candidate_answer = answers.get(str(qid), answers.get(qid, ""))
        qa_pairs.append({
            "id": qid,
            "type": q.get("type", "qa"),
            "question": q.get("question", ""),
            "expected_answer": q.get("expected_answer", ""),
            "options": q.get("options"),
            "correct_option": q.get("correct_option"),
            "candidate_answer": candidate_answer,
        })

    user_prompt = (
        "Evaluate the following interview Q&A pairs and return the JSON "
        "report described in the system prompt.\n\n"
        f"{json.dumps(qa_pairs, indent=2)}"
    )

    messages = [
        {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    raw = _call_groq(messages, temperature=0.3, max_tokens=3000)
    result = _extract_json(raw)

    # Defensive normalization in case the model omits aggregate fields
    q_results = result.get("question_results", [])
    if q_results and "overall_score" not in result:
        total = sum(r.get("score", 0) for r in q_results)
        max_total = sum(r.get("max_score", 10) for r in q_results) or 1
        result["overall_score"] = total
        result["overall_percentage"] = round((total / max_total) * 100, 1)
        result["correct_count"] = sum(1 for r in q_results if r.get("correct"))
        result["incorrect_count"] = len(q_results) - result["correct_count"]

    return result
