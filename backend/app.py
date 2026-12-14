"""Flask API for the AI mock-interview assistant ("Natalie").

Run:  python app.py   then open http://127.0.0.1:5000
"""
from __future__ import annotations

import hmac
import logging
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from interview import InterviewEngine, NoDocumentsError, SessionStateError, SUBJECTS
from rag import (
    KINDS,
    MAX_FILE_BYTES,
    DocumentError,
    build_knowledge_base,
    is_valid_workspace_id,
    new_workspace_id,
)
from services import ServiceError, open_tts_stream, transcribe

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
ALLOWED_AUDIO_SUFFIXES = {".webm", ".m4a", ".mp4", ".wav", ".ogg", ".mp3"}
EXPOSED_HEADERS = ["X-Session-Id", "X-Question-Number", "X-Interview-Complete", "X-Question-Text"]
LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$")


def build_engine() -> InterviewEngine:
    from langchain.chat_models import init_chat_model

    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Copy .env.example to .env and fill it in.")
    name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    common = dict(api_key=key, timeout=45, max_retries=2)
    chat = init_chat_model(f"google_genai:{name}", temperature=0.7, **common)
    grader = init_chat_model(f"google_genai:{name}", temperature=0.0, **common)
    return InterviewEngine(chat, grader, knowledge=build_knowledge_base())


def create_app(engine=None, stt=transcribe, tts=open_tts_stream) -> Flask:
    engine = engine or build_engine()
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
    # The UI is served by Flask itself (same origin). CORS only matters if the
    # frontend is opened from another local dev server.
    CORS(app, origins=[LOCAL_ORIGIN, "null"], expose_headers=EXPOSED_HEADERS)

    def error(message: str, status: int):
        return jsonify({"success": False, "error": message}), status

    # Optional shared password for public deployments (the username can be anything).
    password = os.getenv("APP_PASSWORD")

    @app.before_request
    def require_password():
        if not password or request.path == "/health":
            return None
        auth = request.authorization
        if auth and hmac.compare_digest((auth.password or "").encode(), password.encode()):
            return None
        return Response("Password required", 401, {"WWW-Authenticate": 'Basic realm="Natalie"'})

    def spoken_response(session, text: str, complete: bool = False):
        """Return `text` as streamed MP3, or as JSON if text-to-speech is down."""
        meta = {
            "X-Session-Id": session.id,
            "X-Question-Number": str(session.question_number),
            "X-Interview-Complete": "true" if complete else "false",
        }
        try:
            stream = tts(text)
        except ServiceError:
            log.exception("TTS unavailable, falling back to text")
            return jsonify({
                "success": True, "tts_failed": True, "text": text,
                "session_id": session.id, "question_number": session.question_number,
                "complete": complete,
            })
        headers = {**meta, "X-Question-Text": quote(text), "Cache-Control": "no-store"}
        return Response(stream, mimetype="audio/mpeg", headers=headers)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/start-interview")
    def start_interview():
        data = request.get_json(silent=True) or {}
        subject = data.get("subject", "Python")
        if subject not in SUBJECTS:
            return error(f"Unknown subject. Choose one of: {', '.join(SUBJECTS)}", 400)
        workspace_id = data.get("workspace_id")
        if not is_valid_workspace_id(workspace_id):
            workspace_id = None
        try:
            session = engine.start(subject, workspace_id)
        except NoDocumentsError as exc:
            return error(str(exc), 400)
        except Exception:
            log.exception("Could not start interview")
            return error("The AI service is unavailable. Please try again.", 502)
        log.info("session %s started (%s)", session.id[:8], subject)
        return spoken_response(session, session.current_question)

    @app.post("/submit-answer")
    def submit_answer():
        session = engine.get_session(request.form.get("session_id"))
        if session is None:
            return error("Interview session not found or expired. Please start a new interview.", 404)
        audio = request.files.get("audio")
        if audio is None:
            return error("No audio file was uploaded.", 400)

        suffix = Path(audio.filename or "").suffix.lower()
        if suffix not in ALLOWED_AUDIO_SUFFIXES:
            suffix = ".webm"
        fd, path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        try:
            audio.save(path)
            answer = stt(path)
        except ServiceError as exc:
            log.error("STT failed: %s", exc)
            return error("Could not transcribe your answer. Please try again.", 502)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

        if not re.search(r"\w", answer):
            # Never invent an answer for the model to "acknowledge".
            return jsonify({
                "success": True, "retry": True,
                "message": "I couldn't hear anything. Please record your answer again.",
            })

        try:
            reply, complete = engine.submit_answer(session, answer)
        except SessionStateError as exc:
            return error(str(exc), 409)
        except Exception:
            log.exception("Could not generate the next turn")
            return error("The AI service failed. Please press Submit Answer again.", 502)
        log.info("session %s answered (%d chars) complete=%s", session.id[:8], len(answer), complete)
        return spoken_response(session, reply, complete)

    @app.post("/get-feedback")
    def get_feedback():
        data = request.get_json(silent=True) or {}
        session = engine.get_session(data.get("session_id"))
        if session is None:
            return error("Interview session not found or expired.", 404)
        try:
            feedback = engine.feedback(session)
        except Exception:
            log.exception("Feedback failed")
            return error("Could not generate feedback. Please retry.", 502)
        return jsonify({"success": True, "feedback": feedback})

    # ------------------------------------------------------------------ documents (RAG)
    def no_rag():
        return error("Document features are not available on this server.", 503)

    @app.post("/upload")
    def upload_document():
        kb = engine.knowledge
        if kb is None:
            return no_rag()
        kind = request.form.get("kind", "")
        if kind not in KINDS:
            return error("Choose a document type: resume, jd or notes.", 400)
        file = request.files.get("file")
        if file is None or not file.filename:
            return error("No file was uploaded.", 400)
        workspace_id = request.form.get("workspace_id") or new_workspace_id()
        if not is_valid_workspace_id(workspace_id):
            return error("Invalid workspace.", 400)
        data = file.read(MAX_FILE_BYTES + 1)
        try:
            chunks = kb.ingest(workspace_id, kind, file.filename, data)
        except DocumentError as exc:
            return error(str(exc), 422)
        except Exception:
            log.exception("Document ingestion failed")
            return error("Could not process the document. Please try again.", 500)
        log.info("workspace %s: stored %s (%d chunks)", workspace_id[:8], kind, chunks)
        return jsonify({
            "success": True, "workspace_id": workspace_id, "kind": kind,
            "chunks": chunks, "documents": kb.summary(workspace_id),
        })

    @app.get("/documents")
    def list_documents():
        kb = engine.knowledge
        if kb is None:
            return no_rag()
        workspace_id = request.args.get("workspace_id", "")
        docs = kb.summary(workspace_id) if is_valid_workspace_id(workspace_id) else {}
        return jsonify({"success": True, "documents": docs})

    @app.delete("/documents")
    def clear_documents():
        kb = engine.knowledge
        if kb is None:
            return no_rag()
        workspace_id = request.args.get("workspace_id", "")
        if is_valid_workspace_id(workspace_id):
            kb.drop(workspace_id)
        return jsonify({"success": True, "documents": {}})

    @app.post("/generate-qa")
    def generate_qa():
        if engine.knowledge is None:
            return no_rag()
        data = request.get_json(silent=True) or {}
        workspace_id = data.get("workspace_id")
        if not is_valid_workspace_id(workspace_id):
            return error("Upload a resume, job description or notes first.", 400)
        try:
            count = int(data.get("count", 5))
        except (TypeError, ValueError):
            count = 5
        try:
            items = engine.generate_qa(workspace_id, count, str(data.get("topic") or ""))
        except NoDocumentsError as exc:
            return error(str(exc), 400)
        except Exception:
            return jsonify({"error": "The AI service is unavailable. Please try again."}), 502
        if not items:
            return error("Could not write questions from this material. Try a different topic.", 422)
        return jsonify({"success": True, "items": items})

    @app.errorhandler(413)
    def too_large(_):
        return error("The uploaded file is too large.", 413)

    return app


if __name__ == "__main__":
    for var in ("GOOGLE_API_KEY", "MURF_API_KEY", "ASSEMBLYAI_API_KEY"):
        if not os.getenv(var):
            log.warning("%s is not set - check your .env file", var)
    application = create_app()
    # Sessions live in memory, so run a single process (threaded is fine).
    application.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG") == "1",
        threaded=True,
    )
