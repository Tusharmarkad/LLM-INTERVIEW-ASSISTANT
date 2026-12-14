"""Speech services: AssemblyAI (speech-to-text) and Murf (text-to-speech)."""
from __future__ import annotations

import logging
import os
from typing import Iterator

import assemblyai as aai
import requests

log = logging.getLogger(__name__)

MURF_URL = "https://global.api.murf.ai/v1/speech/stream"


class ServiceError(Exception):
    """An external speech service failed."""


def transcribe(audio_path: str) -> str:
    """Transcribe an audio file. Returns '' if nothing intelligible was said."""
    key = os.getenv("ASSEMBLYAI_API_KEY")
    if not key:
        raise ServiceError("ASSEMBLYAI_API_KEY is not set.")
    aai.settings.api_key = key
    config = aai.TranscriptionConfig(
        speech_models=["universal-3-pro", "universal-2"],
        language_code="en",
    )
    try:
        transcript = aai.Transcriber().transcribe(audio_path, config=config)
    except Exception as exc:
        raise ServiceError(f"Transcription request failed: {exc}") from exc
    if transcript.status == aai.TranscriptStatus.error:
        raise ServiceError(f"Transcription failed: {transcript.error}")
    return (transcript.text or "").strip()


def open_tts_stream(text: str) -> Iterator[bytes]:
    """Open a Murf stream and return an iterator of raw MP3 bytes.

    The HTTP request is made *now*, so failures raise ServiceError before the
    Flask response starts instead of being streamed to the browser as 'audio'.
    """
    key = os.getenv("MURF_API_KEY")
    if not key:
        raise ServiceError("MURF_API_KEY is not set.")
    payload = {
        "text": text,
        "voiceId": "en-US-natalie",
        "model": "FALCON",
        "locale": "en-US",
        "sampleRate": 24000,
        "format": "MP3",
    }
    try:
        response = requests.post(
            MURF_URL,
            headers={"Content-Type": "application/json", "api-key": key},
            json=payload,
            stream=True,
            timeout=(5, 60),
        )
    except requests.RequestException as exc:
        raise ServiceError(f"Text-to-speech request failed: {exc}") from exc
    if response.status_code != 200:
        body = response.text[:200]
        response.close()
        raise ServiceError(f"Text-to-speech returned HTTP {response.status_code}: {body}")

    def generate() -> Iterator[bytes]:
        try:
            for chunk in response.iter_content(chunk_size=4096):
                if chunk:
                    yield chunk
        finally:
            response.close()

    return generate()
