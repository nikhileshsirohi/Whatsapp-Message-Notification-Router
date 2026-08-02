"""Prompt builders and response schemas for multimodal analysis."""

from __future__ import annotations

from llm.parser import IMAGE_ANALYSIS_SCHEMA, VOICE_ANALYSIS_SCHEMA, JsonDict


IMAGE_SYSTEM_PROMPT = """\
You analyze WhatsApp image attachments for a notification-routing system.
Extract only information visible in the image. Do not infer private facts.
Return concise structured JSON matching the provided schema.
Prefer exact OCR text for dates, deadlines, payment instructions, and URLs.
"""

VOICE_SYSTEM_PROMPT = """\
You analyze WhatsApp voice-note transcripts for a notification-routing system.
Use only the transcript. Return concise structured JSON matching the schema.
Focus on urgency, requested actions, deadlines, and scam/phishing indicators.
"""


def image_user_prompt(message_text: str = "") -> str:
    """Build the user text accompanying an image input."""

    return (
        "Analyze this WhatsApp image attachment. "
        "Extract OCR text, document/poster type, urgency, payment requests, "
        "scam indicators, event information, deadlines, and a short summary. "
        f"Associated message text: {message_text or '[empty]'}"
    )


def voice_summary_prompt(transcript: str) -> str:
    """Build the prompt for voice-note transcript analysis."""

    return (
        "Analyze this WhatsApp voice note transcript for notification routing.\n"
        "Return urgency, scam indicators, action items, deadlines, and a concise "
        "summary.\n\n"
        f"Transcript:\n{transcript or '[empty transcript]'}"
    )


def image_response_format() -> JsonDict:
    """Return Responses API structured-output config for image analysis."""

    return _json_schema_format(
        name="image_media_analysis",
        description="Structured WhatsApp image attachment analysis.",
        schema=IMAGE_ANALYSIS_SCHEMA,
    )


def voice_response_format() -> JsonDict:
    """Return Responses API structured-output config for voice analysis."""

    return _json_schema_format(
        name="voice_media_analysis",
        description="Structured WhatsApp voice-note transcript analysis.",
        schema=VOICE_ANALYSIS_SCHEMA,
    )


def _json_schema_format(name: str, description: str, schema: JsonDict) -> JsonDict:
    """Build the JSON schema response format expected by the Responses API."""

    return {
        "type": "json_schema",
        "name": name,
        "description": description,
        "strict": True,
        "schema": schema,
    }
