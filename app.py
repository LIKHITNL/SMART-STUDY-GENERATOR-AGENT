"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          IBM Smart Study Generator Agent — app.py                           ║
║          Flask application factory, config, blueprint registration          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from pathlib import Path
from flask import Flask, render_template, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

# Load environment variables from .env before anything else
load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
#  Application factory
# ──────────────────────────────────────────────────────────────────────────────

def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    # ── Security & upload config ──────────────────────────────────────────────
    app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")
    app.config["MAX_CONTENT_LENGTH"] = (
        int(os.getenv("MAX_CONTENT_LENGTH_MB", 16)) * 1024 * 1024
    )
    upload_folder = Path(os.getenv("UPLOAD_FOLDER", "uploads"))
    upload_folder.mkdir(parents=True, exist_ok=True)
    app.config["UPLOAD_FOLDER"] = str(upload_folder)

    # ── CORS ──────────────────────────────────────────────────────────────────
    CORS(app, supports_credentials=True)

    # ── Register API blueprint ────────────────────────────────────────────────
    from routes import api
    app.register_blueprint(api)

    # ── Page routes ───────────────────────────────────────────────────────────
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/dashboard")
    def dashboard():
        return render_template("dashboard.html")

    @app.route("/flashcards")
    def flashcards_page():
        return render_template("flashcards.html")

    @app.route("/concept-map")
    def concept_map_page():
        return render_template("concept_map.html")

    @app.route("/favicon.ico")
    def favicon():
        return send_from_directory(
            app.static_folder, "favicon.ico", mimetype="image/vnd.microsoft.icon"
        )

    return app


# ──────────────────────────────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    application = create_app()
    application.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=os.getenv("FLASK_DEBUG", "True").lower() == "true",
    )
