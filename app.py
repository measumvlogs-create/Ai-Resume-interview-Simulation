"""
app.py
------
Flask application for the AI Resume-Based Interview Simulator.

Flow:
  GET  /                  -> upload page
  POST /upload             -> parse resume, generate 10 questions, start session
  GET  /interview          -> interview UI (questions, timer, progress, MCQ/QA)
  POST /submit              -> evaluate answers, compute results
  GET  /results            -> performance dashboard
  POST /more_questions      -> generate 10 additional (non-repeating) questions
  GET  /api/state           -> JSON of current interview state (used by JS)
"""

import os
import uuid
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, jsonify, flash
)
from werkzeug.utils import secure_filename

from resume_parser import parse_resume, allowed_file
from groq_client import generate_interview_questions, evaluate_interview, GroqClientError

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-in-production")

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

# Server-side store for interview state, keyed by a uuid kept in the
# browser session cookie. Flask's signed cookie session is too small to
# hold the full question set + resume text, so we keep the heavy data here
# and only store the lightweight session id client-side.
INTERVIEWS = {}


def get_session_id():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return session["sid"]


def get_state():
    sid = get_session_id()
    return INTERVIEWS.get(sid)


def set_state(data):
    sid = get_session_id()
    INTERVIEWS[sid] = data


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "resume" not in request.files:
        flash("No file selected.")
        return redirect(url_for("index"))

    file = request.files["resume"]
    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a PDF or TXT resume.")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(filepath)

    try:
        resume_text = parse_resume(filepath)
        question_data = generate_interview_questions(resume_text)
    except ValueError as exc:
        flash(str(exc))
        return redirect(url_for("index"))
    except GroqClientError as exc:
        flash(f"AI question generation failed: {exc}")
        return redirect(url_for("index"))
    finally:
        # Clean up the uploaded file; we only need the extracted text.
        if os.path.exists(filepath):
            os.remove(filepath)

    state = {
        "resume_text": resume_text,
        "domain": question_data.get("domain", "General"),
        "skills": question_data.get("skills", []),
        "projects": question_data.get("projects", []),
        "questions": question_data["questions"],
        "asked_topics": [q.get("topic", "") for q in question_data["questions"]],
        "answers": {},
        "results": None,
        "started_at": datetime.utcnow().isoformat(),
        "round": 1,
    }
    set_state(state)
    return redirect(url_for("interview"))


@app.route("/interview")
def interview():
    state = get_state()
    if not state:
        flash("Please upload a resume to begin.")
        return redirect(url_for("index"))
    return render_template(
        "interview.html",
        domain=state["domain"],
        skills=state["skills"],
        projects=state["projects"],
        questions=state["questions"],
    )


@app.route("/api/state")
def api_state():
    state = get_state()
    if not state:
        return jsonify({"error": "No active interview"}), 404
    return jsonify({
        "domain": state["domain"],
        "skills": state["skills"],
        "projects": state["projects"],
        "questions": state["questions"],
    })


@app.route("/submit", methods=["POST"])
def submit():
    state = get_state()
    if not state:
        return jsonify({"error": "No active interview"}), 404

    answers = request.get_json(silent=True) or {}
    state["answers"] = answers

    try:
        results = evaluate_interview(state["questions"], answers)
    except GroqClientError as exc:
        return jsonify({"error": str(exc)}), 500

    state["results"] = results
    set_state(state)
    return jsonify({"redirect": url_for("results")})


@app.route("/results")
def results():
    state = get_state()
    if not state or not state.get("results"):
        flash("No completed interview found. Please take the interview first.")
        return redirect(url_for("index"))
    return render_template(
        "results.html",
        domain=state["domain"],
        results=state["results"],
        questions=state["questions"],
        answers=state["answers"],
        round=state.get("round", 1),
    )


@app.route("/more_questions", methods=["POST"])
def more_questions():
    state = get_state()
    if not state:
        return jsonify({"error": "No active interview"}), 404

    try:
        question_data = generate_interview_questions(
            state["resume_text"],
            existing_topics=state.get("asked_topics", []),
        )
    except GroqClientError as exc:
        return jsonify({"error": str(exc)}), 500

    state["questions"] = question_data["questions"]
    state["asked_topics"] = state.get("asked_topics", []) + [
        q.get("topic", "") for q in question_data["questions"]
    ]
    state["answers"] = {}
    state["results"] = None
    state["round"] = state.get("round", 1) + 1
    set_state(state)
    return jsonify({"redirect": url_for("interview")})


@app.route("/restart")
def restart():
    sid = get_session_id()
    INTERVIEWS.pop(sid, None)
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
