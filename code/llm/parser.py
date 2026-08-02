"""Validation and normalization for LLM structured JSON outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any


JsonDict = dict[str, Any]


@dataclass(frozen=True)
class ImageAnalysis:
    """Structured image analysis consumed by later routing stages."""

    media_id: str
    ocr_text: str = ""
    document_type: str = "unknown"
    urgency: str = "unknown"
    payment_requests: list[str] = field(default_factory=list)
    scam_indicators: list[str] = field(default_factory=list)
    event_information: list[str] = field(default_factory=list)
    deadlines: list[str] = field(default_factory=list)
    summary: str = ""
    confidence: float = 0.0
    status: str = "ok"
    error: str = ""


@dataclass(frozen=True)
class VoiceAnalysis:
    """Structured voice-note analysis consumed by later routing stages."""

    media_id: str
    transcript: str = ""
    summary: str = ""
    urgency: str = "unknown"
    scam_indicators: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    deadlines: list[str] = field(default_factory=list)
    confidence: float = 0.0
    status: str = "ok"
    error: str = ""


IMAGE_ANALYSIS_SCHEMA: JsonDict = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "ocr_text": {"type": "string"},
        "document_type": {"type": "string"},
        "urgency": {"type": "string", "enum": ["none", "low", "medium", "high", "unknown"]},
        "payment_requests": {"type": "array", "items": {"type": "string"}},
        "scam_indicators": {"type": "array", "items": {"type": "string"}},
        "event_information": {"type": "array", "items": {"type": "string"}},
        "deadlines": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": [
        "ocr_text",
        "document_type",
        "urgency",
        "payment_requests",
        "scam_indicators",
        "event_information",
        "deadlines",
        "summary",
        "confidence",
    ],
}

VOICE_ANALYSIS_SCHEMA: JsonDict = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": {"type": "string"},
        "urgency": {"type": "string", "enum": ["none", "low", "medium", "high", "unknown"]},
        "scam_indicators": {"type": "array", "items": {"type": "string"}},
        "action_items": {"type": "array", "items": {"type": "string"}},
        "deadlines": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": [
        "summary",
        "urgency",
        "scam_indicators",
        "action_items",
        "deadlines",
        "confidence",
    ],
}


def parse_image_analysis(media_id: str, payload: str | JsonDict) -> ImageAnalysis:
    """Validate and normalize an image-analysis response."""

    data = _coerce_dict(payload)
    return ImageAnalysis(
        media_id=media_id,
        ocr_text=_string(data.get("ocr_text")),
        document_type=_string(data.get("document_type"), default="unknown"),
        urgency=_enum(data.get("urgency"), {"none", "low", "medium", "high", "unknown"}),
        payment_requests=_string_list(data.get("payment_requests")),
        scam_indicators=_string_list(data.get("scam_indicators")),
        event_information=_string_list(data.get("event_information")),
        deadlines=_string_list(data.get("deadlines")),
        summary=_string(data.get("summary")),
        confidence=_confidence(data.get("confidence")),
    )


def parse_voice_analysis(
    media_id: str, transcript: str, payload: str | JsonDict
) -> VoiceAnalysis:
    """Validate and normalize a voice-analysis response."""

    data = _coerce_dict(payload)
    return VoiceAnalysis(
        media_id=media_id,
        transcript=transcript,
        summary=_string(data.get("summary")),
        urgency=_enum(data.get("urgency"), {"none", "low", "medium", "high", "unknown"}),
        scam_indicators=_string_list(data.get("scam_indicators")),
        action_items=_string_list(data.get("action_items")),
        deadlines=_string_list(data.get("deadlines")),
        confidence=_confidence(data.get("confidence")),
    )


def fallback_image_analysis(media_id: str, error: str) -> ImageAnalysis:
    """Return a safe image-analysis fallback for failed API calls."""

    return ImageAnalysis(media_id=media_id, status="fallback", error=_string(error))


def fallback_voice_analysis(media_id: str, error: str) -> VoiceAnalysis:
    """Return a safe voice-analysis fallback for failed API calls."""

    return VoiceAnalysis(media_id=media_id, status="fallback", error=_string(error))


def image_analysis_to_dict(analysis: ImageAnalysis) -> JsonDict:
    """Serialize image analysis for caching."""

    return {
        "media_id": analysis.media_id,
        "ocr_text": analysis.ocr_text,
        "document_type": analysis.document_type,
        "urgency": analysis.urgency,
        "payment_requests": analysis.payment_requests,
        "scam_indicators": analysis.scam_indicators,
        "event_information": analysis.event_information,
        "deadlines": analysis.deadlines,
        "summary": analysis.summary,
        "confidence": analysis.confidence,
        "status": analysis.status,
        "error": analysis.error,
    }


def voice_analysis_to_dict(analysis: VoiceAnalysis) -> JsonDict:
    """Serialize voice analysis for caching."""

    return {
        "media_id": analysis.media_id,
        "transcript": analysis.transcript,
        "summary": analysis.summary,
        "urgency": analysis.urgency,
        "scam_indicators": analysis.scam_indicators,
        "action_items": analysis.action_items,
        "deadlines": analysis.deadlines,
        "confidence": analysis.confidence,
        "status": analysis.status,
        "error": analysis.error,
    }


def image_analysis_from_cache(data: JsonDict) -> ImageAnalysis:
    """Deserialize cached image analysis."""

    analysis = parse_image_analysis(_string(data.get("media_id")), data)
    return ImageAnalysis(
        **{
            **image_analysis_to_dict(analysis),
            "status": _string(data.get("status"), default="ok"),
            "error": _string(data.get("error")),
        }
    )


def voice_analysis_from_cache(data: JsonDict) -> VoiceAnalysis:
    """Deserialize cached voice analysis."""

    analysis = parse_voice_analysis(
        _string(data.get("media_id")),
        _string(data.get("transcript")),
        data,
    )
    return VoiceAnalysis(
        **{
            **voice_analysis_to_dict(analysis),
            "status": _string(data.get("status"), default="ok"),
            "error": _string(data.get("error")),
        }
    )


def _coerce_dict(payload: str | JsonDict) -> JsonDict:
    """Parse JSON strings and reject non-object payloads."""

    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM response was not valid JSON: {exc}") from exc
    else:
        parsed = payload

    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


def _string(value: object, default: str = "") -> str:
    """Normalize a scalar to string."""

    text = str(value or "").strip()
    return text if text else default


def _string_list(value: object) -> list[str]:
    """Normalize a JSON field into a list of non-empty strings."""

    if not isinstance(value, list):
        return []
    return [_string(item) for item in value if _string(item)]


def _enum(value: object, allowed: set[str]) -> str:
    """Normalize an enum string."""

    text = _string(value, default="unknown").lower()
    return text if text in allowed else "unknown"


def _confidence(value: object) -> float:
    """Normalize confidence into [0, 0.99]."""

    try:
        return round(max(0.0, min(0.99, float(value))), 3)
    except (TypeError, ValueError):
        return 0.0
