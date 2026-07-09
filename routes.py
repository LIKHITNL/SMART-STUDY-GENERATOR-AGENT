"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          IBM Smart Study Generator Agent — routes.py                        ║
║          All Flask API endpoints (REST + file upload + streaming)           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations
import os
import io
import json
import base64
import tempfile
from pathlib import Path

from flask import Blueprint, request, jsonify, session
from werkzeug.utils import secure_filename

import agent as study_agent

# ── optional OCR / document parsing ──────────────────────────────────────────
try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

try:
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

api = Blueprint("api", __name__, url_prefix="/api")

ALLOWED_IMAGE = {"png", "jpg", "jpeg", "gif", "webp"}
ALLOWED_DOC   = {"pdf", "docx", "txt"}
ALLOWED_AUDIO = {"mp3", "wav", "m4a", "ogg"}


def _allowed(filename: str, allowed: set) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


# ── helpers ───────────────────────────────────────────────────────────────────

def _extract_text_from_upload(file) -> str:
    filename = secure_filename(file.filename)
    ext = filename.rsplit(".", 1)[-1].lower()
    data = file.read()

    if ext == "txt":
        return data.decode("utf-8", errors="replace")

    if ext == "pdf" and PDF_AVAILABLE:
        text_parts = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                text_parts.append(page.extract_text() or "")
        return "\n".join(text_parts)

    if ext == "docx" and DOCX_AVAILABLE:
        doc = DocxDocument(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)

    if ext in ALLOWED_IMAGE and OCR_AVAILABLE:
        img = Image.open(io.BytesIO(data))
        return pytesseract.image_to_string(img)

    return f"[Could not extract text from {filename} — library not available]"


# ── Chat endpoints ─────────────────────────────────────────────────────────────

@api.route("/chat", methods=["POST"])
def chat():
    """Handle a chat message (text or text + image/doc attachment)."""
    message = request.form.get("message", "").strip()
    history  = json.loads(request.form.get("history", "[]"))

    # Handle optional file attachment
    extra_context = ""
    if "file" in request.files:
        f = request.files["file"]
        if f and f.filename:
            if _allowed(f.filename, ALLOWED_IMAGE | ALLOWED_DOC):
                extra_context = _extract_text_from_upload(f)
                message = (
                    f"{message}\n\n[ATTACHED CONTENT]:\n{extra_context[:3000]}"
                )

    if not message:
        return jsonify({"error": "Empty message"}), 400

    # Update session history
    if "history" not in session:
        session["history"] = []
    session["history"].append({"role": "user", "content": message})
    session["history"] = session["history"][-20:]  # keep last 20 turns

    response = study_agent.chat_response(message, history)

    session["history"].append({"role": "assistant", "content": response})
    session.modified = True

    return jsonify({"response": response, "history": session["history"]})


@api.route("/clear-history", methods=["POST"])
def clear_history():
    session.pop("history", None)
    return jsonify({"status": "cleared"})


# ── Flashcards ────────────────────────────────────────────────────────────────

@api.route("/flashcards", methods=["POST"])
def flashcards():
    data = request.get_json(force=True)
    topic    = data.get("topic", "")
    num_cards = int(data.get("num_cards", 10))
    if not topic:
        return jsonify({"error": "Topic is required"}), 400
    cards = study_agent.generate_flashcards(topic, num_cards)
    return jsonify({"topic": topic, "cards": cards})


# ── Concept Map ───────────────────────────────────────────────────────────────

@api.route("/concept-map", methods=["POST"])
def concept_map():
    data  = request.get_json(force=True)
    topic = data.get("topic", "")
    if not topic:
        return jsonify({"error": "Topic is required"}), 400
    result = study_agent.generate_concept_map(topic)
    return jsonify({"topic": topic, **result})


# ── Study Plan ────────────────────────────────────────────────────────────────

@api.route("/study-plan", methods=["POST"])
def study_plan():
    data = request.get_json(force=True)
    subjects      = data.get("subjects", [])
    exam_date     = data.get("exam_date", "4 weeks from now")
    hours_per_day = float(data.get("hours_per_day", 4))
    weak_areas    = data.get("weak_areas", [])

    if not subjects:
        return jsonify({"error": "At least one subject required"}), 400

    plan = study_agent.generate_study_plan(subjects, exam_date, hours_per_day, weak_areas)
    return jsonify({"plan": plan})


# ── Document Summary ──────────────────────────────────────────────────────────

@api.route("/summarise", methods=["POST"])
def summarise():
    detail_level = request.form.get("detail_level", "medium")

    if "file" in request.files:
        f = request.files["file"]
        if not f or not f.filename:
            return jsonify({"error": "No file uploaded"}), 400
        if not _allowed(f.filename, ALLOWED_DOC | ALLOWED_IMAGE):
            return jsonify({"error": "Unsupported file type"}), 400
        text = _extract_text_from_upload(f)
    else:
        body = request.get_json(force=True) or {}
        text = body.get("text", "")

    if not text.strip():
        return jsonify({"error": "No text content found"}), 400

    summary = study_agent.summarise_document(text, detail_level)
    return jsonify({"summary": summary})


# ── Exam Alerts ───────────────────────────────────────────────────────────────

@api.route("/exam-alerts", methods=["POST"])
def exam_alerts():
    data = request.get_json(force=True)
    topic     = data.get("topic", "")
    exam_name = data.get("exam", "UPSC Prelims")
    if not topic:
        return jsonify({"error": "Topic is required"}), 400
    alert = study_agent.predict_exam_alerts(topic, exam_name)
    return jsonify({"topic": topic, "exam": exam_name, "alert": alert})


# ── Quiz ──────────────────────────────────────────────────────────────────────

@api.route("/quiz", methods=["POST"])
def quiz():
    data = request.get_json(force=True)
    topic         = data.get("topic", "")
    num_questions = int(data.get("num_questions", 5))
    difficulty    = data.get("difficulty", "medium")
    if not topic:
        return jsonify({"error": "Topic is required"}), 400
    questions = study_agent.generate_quiz(topic, num_questions, difficulty)
    return jsonify({"topic": topic, "questions": questions})


# ── Weak-area Analysis ────────────────────────────────────────────────────────

@api.route("/analyse", methods=["POST"])
def analyse():
    data = request.get_json(force=True)
    quiz_results = data.get("results", [])
    insights = study_agent.analyse_weak_areas(quiz_results)
    return jsonify(insights)


# ── Health check ──────────────────────────────────────────────────────────────

@api.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "agent": "VidyaBot", "model": os.getenv("IBM_LLM_MODEL_ID")})
