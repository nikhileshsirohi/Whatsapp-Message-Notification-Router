"""JSON file cache for media analysis results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, TypeVar

from config import MEDIA_CACHE_DIR


T = TypeVar("T")


class MediaCache:
    """Small persistent cache keyed by media kind and media ID."""

    def __init__(self, cache_dir: Path = MEDIA_CACHE_DIR) -> None:
        """Create a cache rooted at ``cache_dir``."""

        self.cache_dir = cache_dir

    def get_or_create(
        self,
        media_type: str,
        media_id: str,
        loader: Callable[[dict[str, Any]], T],
        factory: Callable[[], T],
        serializer: Callable[[T], dict[str, Any]],
    ) -> T:
        """Return cached analysis or create, store, and return it.

        The factory is called at most once per missing cache entry, which keeps
        expensive API calls from repeating for the same media item.
        """

        path = self._path(media_type, media_id)
        cached = self.read(media_type, media_id)
        if cached is not None:
            return loader(cached)

        analysis = factory()
        self.write_path(path, serializer(analysis))
        return analysis

    def read(self, media_type: str, media_id: str) -> dict[str, Any] | None:
        """Read a cached JSON object if present."""

        path = self._path(media_type, media_id)
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        if data.get("status") == "fallback" and _is_transient_error(data.get("error", "")):
            return None
        return data

    def write_path(self, path: Path, payload: dict[str, Any]) -> None:
        """Write a JSON object atomically enough for local contest use."""

        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
        temp_path.replace(path)

    def _path(self, media_type: str, media_id: str) -> Path:
        """Return cache path for one media item."""

        safe_id = "".join(char if char.isalnum() or char in "-_" else "_" for char in media_id)
        return self.cache_dir / media_type / f"{safe_id}.json"


def _is_transient_error(error: object) -> bool:
    """Return whether a fallback cache entry should be retried."""

    text = str(error or "").lower()
    transient_terms = (
        "openai_api_key",
        "connection error",
        "timeout",
        "rate limit",
        "server",
        "temporarily",
    )
    return any(term in text for term in transient_terms)
