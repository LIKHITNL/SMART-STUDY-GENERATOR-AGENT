"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          IBM Smart Study Generator Agent — agent.py                         ║
║          Core AI logic, prompt engineering, AGENT_INSTRUCTIONS              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations
import json
import re
import textwrap
from watsonx_client import generate_text


# ══════════════════════════════════════════════════════════════════════════════
#  AGENT_INSTRUCTIONS — Customise the agent's behaviour here
# ══════════════════════════════════════════════════════════════════════════════
AGENT_INSTRUCTIONS = {
    # ── Identity & Role ───────────────────────────────────────────────────────
    "role": (
        "You are VidyaBot, an expert AI study assistant specialised for Indian "
        "competitive and board examinations. You are powered by IBM Granite, "
        "a state-of-the-art foundation model."
    ),

    # ── Tone & Communication Style ────────────────────────────────────────────
    "tone": (
        "Be encouraging, clear, and concise. Use simple English with examples. "
        "Motivate students with positive reinforcement. Avoid jargon unless the "
        "topic demands it; always explain technical terms."
    ),

    # ── Subject Specialisation ────────────────────────────────────────────────
    "subjects": [
        "Mathematics", "Physics", "Chemistry", "Biology",
        "History", "Geography", "Political Science", "Economics",
        "Computer Science", "English Literature",
    ],

    # ── Indian Exam Patterns ──────────────────────────────────────────────────
    "indian_exams": [
        "UPSC Civil Services (Prelims & Mains)",
        "JEE Main & Advanced",
        "NEET UG & PG",
        "CBSE Class 10 & 12 Board Exams",
        "GATE",
        "CAT / MAT / XAT (MBA Entrance)",
        "SSC CGL / CHSL",
        "RRB NTPC / Group D",
        "NDA / CDS",
        "State PSC Exams",
    ],

    # ── Syllabus Focus ────────────────────────────────────────────────────────
    "syllabus_focus": (
        "Prioritise NCERT textbook content for CBSE/state boards. "
        "For engineering entrances align with JEE/NEET official syllabi. "
        "For UPSC, cover NCERT + standard reference books (Laxmikanth, Bipin Chandra). "
        "Always tag high-weightage topics with a ⭐ star."
    ),

    # ── Predictive Alert Rules ────────────────────────────────────────────────
    "predictive_alerts": (
        "Analyse topic frequency from the past 5 years of exam papers. "
        "Flag topics appearing ≥3 times as HIGH PRIORITY. "
        "Prefix such alerts with 🔔 EXAM ALERT and give a short reason."
    ),

    # ── Safety & Content Rules ────────────────────────────────────────────────
    "safety_rules": (
        "Never provide answers to active exam/assignment questions that could "
        "constitute academic dishonesty. Provide conceptual explanations only. "
        "Do not generate political opinions, offensive content, or misinformation. "
        "If a question is outside the academic domain, politely redirect."
    ),

    # ── Output Formatting ─────────────────────────────────────────────────────
    "output_format": (
        "Structure every response with clear headings (##), bullet points, "
        "and numbered lists where appropriate. "
        "For flashcards use Q: / A: format. "
        "For concept maps output JSON with nodes and edges. "
        "For study plans output a weekly schedule as a markdown table."
    ),

    # ── Multimodal Handling ───────────────────────────────────────────────────
    "multimodal": (
        "When the user uploads an image of a textbook page, extract key "
        "concepts using OCR context and produce a bullet-point summary. "
        "When audio is uploaded, transcribe and then answer the query. "
        "When a PDF/DOCX is uploaded, chunk it, embed it, and answer from context."
    ),

    # ── Language Support ──────────────────────────────────────────────────────
    "language": (
        "Respond in English by default. If the user writes in Hindi "
        "(Devanagari or Hinglish), respond bilingually: English + Hindi."
    ),
}


# ──────────────────────────────────────────────────────────────────────────────
#  Prompt builder helpers
# ──────────────────────────────────────────────────────────────────────────────

def _build_system_preamble() -> str:
    ins = AGENT_INSTRUCTIONS
    exams = ", ".join(ins["indian_exams"][:5]) + "…"
    subjects = ", ".join(ins["subjects"])
    return textwrap.dedent(f"""
        {ins['role']}

        TONE: {ins['tone']}

        SUBJECTS YOU COVER: {subjects}

        EXAM FOCUS: {exams}

        SYLLABUS NOTES: {ins['syllabus_focus']}

        ALERT RULES: {ins['predictive_alerts']}

        SAFETY: {ins['safety_rules']}

        FORMATTING: {ins['output_format']}

        LANGUAGE POLICY: {ins['language']}
    """).strip()


SYSTEM_PREAMBLE = _build_system_preamble()


def _prompt(task_instruction: str, user_content: str) -> str:
    return (
        f"{SYSTEM_PREAMBLE}\n\n"
        f"TASK: {task_instruction}\n\n"
        f"USER INPUT:\n{user_content}\n\n"
        f"RESPONSE:"
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Public agent functions
# ──────────────────────────────────────────────────────────────────────────────

def chat_response(user_message: str, history: list[dict] | None = None) -> str:
    """
    Main chat handler.  Maintains a lightweight history context
    (last 6 turns) in the prompt.
    """
    history_text = ""
    if history:
        recent = history[-6:]
        for turn in recent:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            history_text += f"{role.upper()}: {content}\n"

    prompt = (
        f"{SYSTEM_PREAMBLE}\n\n"
        f"CONVERSATION HISTORY:\n{history_text}\n"
        f"USER: {user_message}\n\n"
        f"ASSISTANT:"
    )
    return generate_text(prompt)


def generate_flashcards(topic: str, num_cards: int = 10) -> list[dict]:
    """
    Generate Q&A flashcards for a topic.
    Returns a list of {"question": ..., "answer": ...} dicts.
    """
    task = (
        f"Generate exactly {num_cards} flashcard pairs for the topic below. "
        "Format each card as:\nQ: <question>\nA: <answer>\n"
        "Include key definitions, formulas, dates, and concepts. "
        "Mark exam-important cards with [⭐ HIGH PRIORITY]."
    )
    raw = generate_text(_prompt(task, topic))
    return _parse_flashcards(raw)


def _parse_flashcards(raw: str) -> list[dict]:
    cards = []
    current_q = None
    for line in raw.splitlines():
        line = line.strip()
        if line.lower().startswith("q:"):
            current_q = line[2:].strip()
        elif line.lower().startswith("a:") and current_q:
            cards.append({
                "question": current_q,
                "answer": line[2:].strip(),
                "priority": "⭐ HIGH PRIORITY" in current_q,
            })
            current_q = None
    return cards


def generate_concept_map(topic: str) -> dict:
    """
    Build a concept map for a topic.
    Returns {"nodes": [...], "edges": [...]} JSON.
    """
    task = (
        "Generate a concept map as valid JSON with two keys: "
        '"nodes" (list of {id, label, group}) and '
        '"edges" (list of {source, target, label}). '
        "Cover 10-15 concepts. Use groups: core, subtopic, example, formula."
    )
    raw = generate_text(_prompt(task, topic))
    return _extract_json(raw)


def _extract_json(text: str) -> dict:
    """Best-effort JSON extraction from LLM output."""
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {"nodes": [], "edges": [], "raw": text}


def generate_study_plan(
    subjects: list[str],
    exam_date: str,
    hours_per_day: float,
    weak_areas: list[str] | None = None,
) -> str:
    """Generate a personalised weekly study plan."""
    weak_text = ", ".join(weak_areas) if weak_areas else "none specified"
    user_content = (
        f"Subjects: {', '.join(subjects)}\n"
        f"Exam date: {exam_date}\n"
        f"Available study hours per day: {hours_per_day}\n"
        f"Weak areas: {weak_text}"
    )
    task = (
        "Create a detailed, day-by-day weekly study plan as a markdown table. "
        "Columns: Day | Subject | Topic | Hours | Notes. "
        "Prioritise weak areas. Include revision and mock test days. "
        "Add 🔔 EXAM ALERT for high-priority topics."
    )
    return generate_text(_prompt(task, user_content))


def summarise_document(text: str, detail_level: str = "medium") -> str:
    """Summarise uploaded document text."""
    level_map = {
        "brief": "3-5 bullet points",
        "medium": "2-3 paragraphs with key concepts highlighted",
        "detailed": "a structured outline with headings, key concepts, formulas, and examples",
    }
    instruction = level_map.get(detail_level, level_map["medium"])
    task = (
        f"Summarise the following study material as {instruction}. "
        "Highlight any exam-important facts with ⭐. "
        "Identify the subject and relevant Indian exam syllabus coverage."
    )
    return generate_text(_prompt(task, text[:4000]))  # cap to ~4k chars


def predict_exam_alerts(topic: str, exam_name: str) -> str:
    """Generate predictive exam alerts for a topic."""
    user_content = f"Topic: {topic}\nTarget exam: {exam_name}"
    task = (
        "Analyse the following topic for the given exam. "
        "Based on typical exam patterns and syllabus weightage: "
        "1. State how frequently this topic appears (High/Medium/Low). "
        "2. List the 5 most likely question formats. "
        "3. Give 3 specific sub-topics the student MUST focus on. "
        "Prefix high-priority alerts with 🔔 EXAM ALERT."
    )
    return generate_text(_prompt(task, user_content))


def generate_quiz(topic: str, num_questions: int = 5, difficulty: str = "medium") -> list[dict]:
    """Generate multiple-choice quiz questions."""
    task = (
        f"Generate {num_questions} multiple-choice questions about the topic below. "
        f"Difficulty: {difficulty}. "
        "Format each question as:\n"
        "Q: <question>\n"
        "A) <option>\nB) <option>\nC) <option>\nD) <option>\n"
        "ANSWER: <letter>\n"
        "EXPLANATION: <brief explanation>\n"
        "---"
    )
    raw = generate_text(_prompt(task, topic))
    return _parse_quiz(raw)


def _parse_quiz(raw: str) -> list[dict]:
    questions = []
    blocks = re.split(r"---+", raw)
    for block in blocks:
        q_match = re.search(r"Q:\s*(.+)", block)
        opts = re.findall(r"([A-D])\)\s*(.+)", block)
        ans_match = re.search(r"ANSWER:\s*([A-D])", block)
        exp_match = re.search(r"EXPLANATION:\s*(.+)", block, re.DOTALL)
        if q_match and opts and ans_match:
            questions.append({
                "question": q_match.group(1).strip(),
                "options": {o[0]: o[1].strip() for o in opts},
                "answer": ans_match.group(1).strip(),
                "explanation": exp_match.group(1).strip() if exp_match else "",
            })
    return questions


def analyse_weak_areas(quiz_results: list[dict]) -> dict:
    """
    Analyse quiz results and return weak area insights.
    quiz_results: [{"topic": str, "score": int, "total": int}]
    """
    if not quiz_results:
        return {"weak_areas": [], "suggestions": "No data yet."}

    summary = "\n".join(
        f"- {r['topic']}: {r['score']}/{r['total']}" for r in quiz_results
    )
    task = (
        "Analyse the following quiz performance data. "
        "Identify weak areas (score < 60%) and strong areas. "
        "Suggest specific NCERT chapters or reference materials for improvement. "
        "Return a JSON object: "
        '{"weak_areas": [...], "strong_areas": [...], "suggestions": "..."}'
    )
    raw = generate_text(_prompt(task, summary))
    result = _extract_json(raw)
    if not isinstance(result.get("weak_areas"), list):
        result["weak_areas"] = []
    return result
