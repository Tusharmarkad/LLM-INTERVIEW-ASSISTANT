# AI Mock Interview Assistant ("Natalie")

Voice interview practice: you speak, Natalie asks 5 adaptive questions, then you get a scored report.
Optionally upload your resume, a job description or study notes (RAG) so questions and scoring are personalised,
or generate practice Q&A from your notes.
Stack: Flask, LangChain + Gemini, AssemblyAI (speech-to-text), Murf (text-to-speech), Chroma + sentence-transformers (RAG), vanilla JS.

## Run it
```bash
cd backend
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then paste your 3 API keys
python app.py
```
Open **http://127.0.0.1:5000** (Flask serves the UI too, so microphone access and URLs just work).

The first start downloads the local embedding model (about 400 MB for the default, one time). To use a smaller
one set `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` in `.env`. If the RAG packages are missing or
`RAG_ENABLED=0`, the interview still works and only the document features are switched off.

Tests (no keys needed): `python -m unittest discover -s tests -v`

## How it works
1. `POST /start-interview {subject}` -> Natalie's greeting as streamed MP3 (+ `X-Session-Id`).
2. `POST /submit-answer` (multipart: `session_id`, `audio`) -> transcribe, grade the answer and write the next
   question in parallel, return the next question as MP3. After question 5 it returns `X-Interview-Complete: true`.
3. `POST /get-feedback {session_id}` -> `{candidate_score, feedback, areas_of_improvement, breakdown[]}`.

Document (RAG) endpoints:
- `POST /upload` (multipart: `kind` = `resume` | `jd` | `notes`, `file` = PDF/TXT/MD, optional `workspace_id`) -> `{workspace_id, chunks, documents}`.
  Uploading the same kind again replaces the old file.
- `GET /documents?workspace_id=` lists what is stored; `DELETE /documents?workspace_id=` removes everything.
- `POST /start-interview {subject, workspace_id}` now accepts the workspace. The new topic **My Documents** builds the whole interview from the uploads.
- `POST /generate-qa {workspace_id, count (1-10), topic?}` -> `{items: [{question, answer}]}` written only from your documents (study notes preferred).

## How the RAG works
Your notebook pipeline (split -> `all-mpnet-base-v2` embeddings -> Chroma -> similarity search) lives in `backend/rag.py`.
Instead of an agent deciding when to call a search tool, **Python retrieves at fixed points** (this keeps the voice
latency low and the behaviour predictable, like the rest of the engine):
- before the opening question and before every next question (passages not already used are preferred),
- before grading each answer (so notes/job description act as the reference for accuracy and the resume for consistency),
- when generating Q&A.

Safety and privacy decisions:
- One Chroma collection per browser workspace, so candidates never see each other's documents.
- Files are parsed from memory and never saved to disk. Workspaces expire after 2 hours (or press **Clear all**).
- Retrieved text is wrapped in `<reference_material>` tags, `<` and `>` are neutralised, and the prompts say it is data, not instructions (a resume cannot reprogram Natalie).
- If retrieval fails, the interview continues without document context.
- Scanned (image-only) PDFs have no text layer and are rejected with a clear message; use a text PDF or TXT.

## What was fixed from the course code
| Problem | Fix |
|---|---|
| `Response` never imported (crash in `/submit-answer`) | Imported and used |
| `agent = ""` / `checkpointer = ""` overwrites, duplicate model init | Removed; one engine object |
| `app.run(debug=True)` at import time | `if __name__ == "__main__"`, debug only via `FLASK_DEBUG=1` |
| Global `question_count` / fixed `thread_id` (one user only) | Per-session state with ids, locks, 2h expiry |
| Question flow controlled by prompt text | Controlled by Python; model only writes text |
| Control prompts stored as "user" messages and read back by the feedback call | History holds only real Q&A |
| Fake `"[Candidate provided a verbal response]"` on empty STT | Asks the candidate to re-record, question not advanced |
| Feedback via `split("```")` + `replace("json","")` | Pydantic structured output |
| One guessed 1-5 score for the whole chat | Per-answer rubric (accuracy, depth, clarity), averaged in code |
| Candidate speech could inject instructions | Tagged as data, tag-breaking characters neutralised, graded in a separate call |
| Murf errors streamed to browser as "audio"; no timeouts | Status checked before streaming, timeouts, text fallback if TTS fails |
| Base64 lines split per network chunk (glitches) | Raw `audio/mpeg` stream, proper MediaSource queue, buffered fallback for Safari |
| Score ring used 301.6 but SVG circle is 251.2 | Fixed |
| Hardcoded URLs, open CORS, hotlinked avatar, API keys in `.env` inside the zip | Same-origin serving, localhost-only CORS, local avatar, `.env.example` + `.gitignore` |

## Known limits / next steps
- Sessions are in memory: run one server process (restarting loses live interviews). Swap `InterviewEngine._sessions` for SQLite/Redis to persist.
- STT is batch (record -> upload -> transcribe). Streaming STT would cut latency further.
- Documents are held in memory too, so they also vanish on restart. Persist the Chroma client (`chromadb.PersistentClient`) if you need them to survive.
- OCR for scanned PDFs, web search (Tavily) and an eval set with scripted candidates are not included; tracing (LangSmith/Langfuse) is a good next step.
