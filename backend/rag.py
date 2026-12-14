"""Document knowledge base (RAG) for the interview assistant.

This is the pipeline from the notebook (split -> embed with a local
sentence-transformers model -> Chroma -> similarity search), reorganised so it
is safe to use inside a multi-user web app:

  * One Chroma collection per *workspace* (a random id the browser keeps), so one
    candidate's resume is never retrieved for another candidate.
  * Everything is in memory. Uploaded files are parsed from bytes and never
    written to disk; workspaces expire together with interview sessions.
  * Re-uploading the same kind of document replaces the old one, and every chunk
    has a stable id, so nothing is ever duplicated.
  * Retrieved text is returned as plain data. The caller wraps and sanitises it
    before it reaches a prompt.
  * The embedding model is injected, so tests run offline with a fake one.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

log = logging.getLogger(__name__)

KINDS = ("resume", "jd", "notes")
KIND_LABELS = {"resume": "Resume", "jd": "Job description", "notes": "Study notes"}
ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_CHARS_PER_FILE = 200_000
MAX_PDF_PAGES = 80
MAX_WORKSPACES = 200          # memory guard for a single-process server
WORKSPACE_TTL_SECONDS = 2 * 60 * 60
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
_WORKSPACE_ID = re.compile(r"^[0-9a-f]{32}$")


class DocumentError(Exception):
    """The uploaded document cannot be used (message is safe to show the user)."""


@dataclass(frozen=True)
class Chunk:
    text: str
    kind: str
    source: str
    page: Optional[int]
    chunk_id: str


def is_valid_workspace_id(value: object) -> bool:
    return isinstance(value, str) and bool(_WORKSPACE_ID.match(value))


def new_workspace_id() -> str:
    return uuid.uuid4().hex


def default_embeddings():
    """Hosted Gemini embeddings by default (small memory footprint).

    Set EMBEDDING_MODEL=sentence-transformers/... to use a local model instead
    (needs requirements-local.txt).
    """
    name = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
    log.info("Using embedding model %s", name)
    if name.startswith("sentence-transformers/"):
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=name)
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=name)


def extract_text(filename: str, data: bytes) -> list[tuple[str, Optional[int]]]:
    """Return [(text, page_number_or_None)] for a PDF / TXT / MD upload."""
    suffix = os.path.splitext(filename or "")[1].lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise DocumentError("Unsupported file type. Upload a PDF, TXT or MD file.")
    if not data:
        raise DocumentError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError("The file is too large (limit 5 MB).")

    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise DocumentError("Password-protected PDFs are not supported.")
            pages = []
            for number, page in enumerate(reader.pages[:MAX_PDF_PAGES], 1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append((text, number))
        except DocumentError:
            raise
        except (PyPdfError, ValueError, OSError, KeyError):
            raise DocumentError("Could not read this PDF. Try exporting it again.") from None
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        pages = [(text.strip(), None)] if text.strip() else []

    if not pages:
        raise DocumentError(
            "No readable text was found. Scanned/image-only PDFs are not supported; "
            "upload a text-based PDF or a TXT file."
        )
    total = 0
    clipped = []
    for text, number in pages:
        room = MAX_CHARS_PER_FILE - total
        if room <= 0:
            break
        clipped.append((text[:room], number))
        total += len(clipped[-1][0])
    return clipped


class KnowledgeBase:
    def __init__(self, embeddings=None, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        import chromadb
        from chromadb.config import Settings
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        self._embeddings = embeddings if embeddings is not None else default_embeddings()
        self._client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._lock = threading.RLock()
        self._stores: dict = {}
        self._files: dict[str, dict[str, dict]] = {}
        self._active: dict[str, float] = {}

    # ---- internals
    def _store(self, workspace_id: str):
        from langchain_chroma import Chroma

        store = self._stores.get(workspace_id)
        if store is None:
            store = Chroma(
                client=self._client,
                collection_name=f"ws_{workspace_id}",
                embedding_function=self._embeddings,
            )
            self._stores[workspace_id] = store
        return store

    @staticmethod
    def _where(kinds: Optional[Iterable[str]]):
        wanted = [k for k in (kinds or ()) if k in KINDS]
        if not wanted or len(set(wanted)) == len(KINDS):
            return None
        if len(wanted) == 1:
            return {"kind": wanted[0]}
        return {"kind": {"$in": wanted}}

    # ---- public API
    def ingest(self, workspace_id: str, kind: str, filename: str, data: bytes) -> int:
        """Parse, chunk, embed and store a document. Replaces the previous one of this kind."""
        if not is_valid_workspace_id(workspace_id):
            raise DocumentError("Invalid workspace.")
        if kind not in KINDS:
            raise DocumentError("Unknown document type.")
        pages = extract_text(filename, data)

        from langchain_core.documents import Document

        safe_name = os.path.basename(filename or "document")[:80]
        docs = []
        for text, number in pages:
            for part in self._splitter.split_text(text):
                if not part.strip():
                    continue
                chunk_id = hashlib.md5(f"{kind}|{number}|{part}".encode("utf-8")).hexdigest()
                meta = {"kind": kind, "source": safe_name, "chunk_id": chunk_id}
                if number is not None:
                    meta["page"] = number
                docs.append(Document(page_content=part, metadata=meta))
        if not docs:
            raise DocumentError("No readable text was found in this file.")
        # identical text twice in one file would collide on id
        unique = {d.metadata["chunk_id"]: d for d in docs}
        docs = list(unique.values())

        with self._lock:
            if workspace_id not in self._files and len(self._files) >= MAX_WORKSPACES:
                self.purge_expired(WORKSPACE_TTL_SECONDS)
                if len(self._files) >= MAX_WORKSPACES:
                    raise DocumentError("The server is busy. Please try again later.")
            store = self._store(workspace_id)
            old = store.get(where={"kind": kind}).get("ids", [])
            if old:
                store.delete(ids=old)
            store.add_documents(docs, ids=[d.metadata["chunk_id"] for d in docs])
            self._files.setdefault(workspace_id, {})[kind] = {"filename": safe_name, "chunks": len(docs)}
            self._active[workspace_id] = time.time()
        return len(docs)

    def summary(self, workspace_id: str) -> dict:
        with self._lock:
            return {k: dict(v) for k, v in self._files.get(workspace_id, {}).items()}

    def has_documents(self, workspace_id: Optional[str]) -> bool:
        return bool(workspace_id) and bool(self.summary(workspace_id))

    def touch(self, workspace_id: Optional[str]) -> None:
        if workspace_id:
            with self._lock:
                if workspace_id in self._files:
                    self._active[workspace_id] = time.time()

    def search(
        self,
        workspace_id: str,
        query: str,
        k: int = 3,
        kinds: Optional[Sequence[str]] = None,
        exclude_ids: Iterable[str] = (),
    ) -> list[Chunk]:
        """Top-k chunks for `query`, preferring chunks not in `exclude_ids`."""
        if not self.has_documents(workspace_id) or not query.strip():
            return []
        exclude = set(exclude_ids)
        with self._lock:
            store = self._store(workspace_id)
            found = store.similarity_search(query, k=k + len(exclude), filter=self._where(kinds))
        chunks = [self._to_chunk(d) for d in found]
        fresh = [c for c in chunks if c.chunk_id not in exclude]
        stale = [c for c in chunks if c.chunk_id in exclude]
        return (fresh + stale)[:k]

    def sample(
        self, workspace_id: str, kinds: Optional[Sequence[str]] = None, k: int = 6
    ) -> list[Chunk]:
        """Up to k chunks spread evenly across the documents (used when no query is given)."""
        if not self.has_documents(workspace_id):
            return []
        with self._lock:
            got = self._store(workspace_id).get(where=self._where(kinds), include=["documents", "metadatas"])
        items = list(zip(got.get("documents", []), got.get("metadatas", [])))
        items.sort(key=lambda it: (it[1].get("kind", ""), it[1].get("page") or 0, it[1].get("chunk_id", "")))
        if len(items) > k:
            step = len(items) / k
            items = [items[int(i * step)] for i in range(k)]
        return [self._from_parts(text, meta) for text, meta in items]

    def drop(self, workspace_id: str) -> None:
        with self._lock:
            self._stores.pop(workspace_id, None)
            self._files.pop(workspace_id, None)
            self._active.pop(workspace_id, None)
            try:
                self._client.delete_collection(f"ws_{workspace_id}")
            except Exception:  # collection may not exist yet
                log.debug("delete_collection skipped for %s", workspace_id[:8])

    def purge_expired(self, ttl_seconds: float) -> int:
        cutoff = time.time() - ttl_seconds
        with self._lock:
            stale = [w for w, seen in self._active.items() if seen < cutoff]
        for workspace_id in stale:
            self.drop(workspace_id)
        return len(stale)

    # ---- conversion
    @staticmethod
    def _from_parts(text: str, meta: dict) -> Chunk:
        return Chunk(
            text=text,
            kind=meta.get("kind", "notes"),
            source=meta.get("source", ""),
            page=meta.get("page"),
            chunk_id=meta.get("chunk_id", hashlib.md5(text.encode("utf-8")).hexdigest()),
        )

    @classmethod
    def _to_chunk(cls, doc) -> Chunk:
        return cls._from_parts(doc.page_content, doc.metadata or {})


def build_knowledge_base() -> Optional[KnowledgeBase]:
    """Create the knowledge base, or return None if RAG is disabled/unavailable.

    The interview itself works without it; only document features are switched off.
    """
    if os.getenv("RAG_ENABLED", "1").lower() in ("0", "false", "no"):
        log.info("RAG disabled by RAG_ENABLED=0")
        return None
    try:
        return KnowledgeBase()
    except Exception as exc:  # missing packages, model download failure, ...
        log.warning("Document features disabled (%s: %s). Install the RAG packages from requirements.txt.",
                    type(exc).__name__, exc)
        return None
