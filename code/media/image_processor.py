"""OpenAI-backed image analysis with persistent caching."""

from __future__ import annotations

from pathlib import Path

from llm.client import OpenAIClient
from llm.parser import (
    ImageAnalysis,
    fallback_image_analysis,
    image_analysis_from_cache,
    image_analysis_to_dict,
    parse_image_analysis,
)
from llm.prompts import IMAGE_SYSTEM_PROMPT, image_response_format, image_user_prompt
from media.cache import MediaCache
from schemas import DatasetBundle, DatasetIndexes


def analyze_image(
    image_id: str,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
    message_text: str = "",
    cache: MediaCache | None = None,
    client: OpenAIClient | None = None,
) -> ImageAnalysis:
    """Analyze an image attachment, returning cached results when available."""

    media_cache = cache or MediaCache()

    def factory() -> ImageAnalysis:
        return _analyze_uncached(image_id, bundle, indexes, message_text, client)

    return media_cache.get_or_create(
        media_type="image",
        media_id=image_id,
        loader=image_analysis_from_cache,
        factory=factory,
        serializer=image_analysis_to_dict,
    )


def _analyze_uncached(
    image_id: str,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
    message_text: str,
    client: OpenAIClient | None,
) -> ImageAnalysis:
    """Call OpenAI for image analysis, with graceful failure."""

    media_row = indexes.images_by_id.get(image_id)
    if not media_row:
        return fallback_image_analysis(image_id, "Unknown image_id")

    image_path = bundle.dataset_dir / str(media_row.get("file_path", ""))
    if not image_path.is_file():
        return fallback_image_analysis(image_id, f"Image file missing: {image_path}")

    if not OpenAIClient.api_key_is_configured():
        return fallback_image_analysis(image_id, "OPENAI_API_KEY is not configured")

    try:
        llm_client = client or OpenAIClient()
        raw = llm_client.analyze_image_json(
            image_path=Path(image_path),
            system_prompt=IMAGE_SYSTEM_PROMPT,
            user_prompt=image_user_prompt(message_text),
            response_format=image_response_format(),
        )
        return parse_image_analysis(image_id, raw)
    except Exception as exc:
        return fallback_image_analysis(image_id, str(exc))
