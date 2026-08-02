"""Thin OpenAI SDK wrapper used by multimodal processors."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from config import (
    OPENAI_API_KEY_ENV,
    OPENAI_MAX_RETRIES,
    OPENAI_REQUEST_TIMEOUT_SECONDS,
    OPENAI_TEXT_MODEL,
    OPENAI_TRANSCRIPTION_MODEL,
    OPENAI_VISION_MODEL,
)


class OpenAIClient:
    """Small wrapper that isolates SDK calls from project logic."""

    def __init__(self) -> None:
        """Load ``.env`` and initialize the OpenAI SDK client."""

        load_dotenv()
        self.client = OpenAI(
            max_retries=OPENAI_MAX_RETRIES,
            timeout=OPENAI_REQUEST_TIMEOUT_SECONDS,
        )

    @staticmethod
    def api_key_is_configured() -> bool:
        """Return whether the API key is available after loading ``.env``."""

        load_dotenv()
        return bool(os.getenv(OPENAI_API_KEY_ENV))

    def analyze_image_json(
        self,
        image_path: Path,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any],
        model: str = OPENAI_VISION_MODEL,
    ) -> str:
        """Analyze an image with a vision-capable model and return JSON text."""

        image_url = _image_data_url(image_path)
        response = self.client.responses.create(
            model=model,
            instructions=system_prompt,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": user_prompt},
                        {"type": "input_image", "image_url": image_url, "detail": "high"},
                    ],
                }
            ],
            text={"format": response_format},
        )
        return response.output_text

    def transcribe_audio(
        self,
        audio_path: Path,
        model: str = OPENAI_TRANSCRIPTION_MODEL,
    ) -> str:
        """Transcribe an audio file using the Audio Transcriptions API."""

        with audio_path.open("rb") as audio_file:
            transcript = self.client.audio.transcriptions.create(
                model=model,
                file=audio_file,
                temperature=0,
            )
        return str(getattr(transcript, "text", "") or "")

    def summarize_transcript_json(
        self,
        transcript: str,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any],
        model: str = OPENAI_TEXT_MODEL,
    ) -> str:
        """Summarize a voice transcript and return JSON text."""

        response = self.client.responses.create(
            model=model,
            instructions=system_prompt,
            input=user_prompt,
            text={"format": response_format},
        )
        return response.output_text


def _image_data_url(image_path: Path) -> str:
    """Encode a local image path as a data URL for the Responses API."""

    suffix = image_path.suffix.lower()
    mime_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix, "image/jpeg")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
