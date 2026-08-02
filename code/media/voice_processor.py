"""OpenAI-backed voice-note transcription and analysis with caching."""

from __future__ import annotations

from llm.client import OpenAIClient
from llm.parser import (
    VoiceAnalysis,
    fallback_voice_analysis,
    parse_voice_analysis,
    voice_analysis_from_cache,
    voice_analysis_to_dict,
)
from llm.prompts import VOICE_SYSTEM_PROMPT, voice_response_format, voice_summary_prompt
from media.cache import MediaCache
from schemas import DatasetBundle, DatasetIndexes


def analyze_voice_note(
    voice_note_id: str,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
    cache: MediaCache | None = None,
    client: OpenAIClient | None = None,
) -> VoiceAnalysis:
    """Transcribe and analyze a voice note, returning cached results when present."""

    media_cache = cache or MediaCache()

    def factory() -> VoiceAnalysis:
        return _analyze_uncached(voice_note_id, bundle, indexes, client)

    return media_cache.get_or_create(
        media_type="voice",
        media_id=voice_note_id,
        loader=voice_analysis_from_cache,
        factory=factory,
        serializer=voice_analysis_to_dict,
    )


def _analyze_uncached(
    voice_note_id: str,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
    client: OpenAIClient | None,
) -> VoiceAnalysis:
    """Call OpenAI for transcription and transcript analysis, with fallback."""

    media_row = indexes.voice_notes_by_id.get(voice_note_id)
    if not media_row:
        return fallback_voice_analysis(voice_note_id, "Unknown voice_note_id")

    audio_path = bundle.dataset_dir / str(media_row.get("file_path", ""))
    if not audio_path.is_file():
        return fallback_voice_analysis(voice_note_id, f"Voice file missing: {audio_path}")

    if not OpenAIClient.api_key_is_configured():
        return fallback_voice_analysis(voice_note_id, "OPENAI_API_KEY is not configured")

    try:
        llm_client = client or OpenAIClient()
        transcript = llm_client.transcribe_audio(audio_path)
    except Exception as exc:
        return fallback_voice_analysis(voice_note_id, str(exc))

    try:
        raw = llm_client.summarize_transcript_json(
            transcript=transcript,
            system_prompt=VOICE_SYSTEM_PROMPT,
            user_prompt=voice_summary_prompt(transcript),
            response_format=voice_response_format(),
        )
        return parse_voice_analysis(voice_note_id, transcript, raw)
    except Exception as exc:
        fallback = fallback_voice_analysis(voice_note_id, str(exc))
        return VoiceAnalysis(
            media_id=fallback.media_id,
            transcript=transcript,
            status=fallback.status,
            error=fallback.error,
        )
