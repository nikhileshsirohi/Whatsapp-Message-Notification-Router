"""Build enriched message objects for downstream routing modules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re

from context.personalization import (
    BusinessRelationshipSummary,
    GroupEngagementSummary,
    SenderFamiliaritySummary,
    UserProfileSummary,
    is_in_quiet_hours,
    summarize_business_relationship,
    summarize_group_engagement,
    summarize_sender_familiarity,
    summarize_user_profile,
)
from schemas import DatasetBundle, DatasetIndexes, Row


@dataclass(frozen=True)
class MediaReference:
    """Resolved media metadata for an incoming message."""

    media_type: str
    media_id: str
    relative_path: str
    absolute_path: Path
    exists: bool


@dataclass(frozen=True)
class MessageStats:
    """Deterministic features extracted directly from an incoming message."""

    text_length: int
    word_count: int
    forwarded_count: int
    has_direct_mention: bool
    direct_mentions: tuple[str, ...]
    contains_url_like_text: bool
    created_hour: int | None
    in_quiet_hours: bool
    lexical_tags: tuple[str, ...]


@dataclass(frozen=True)
class EnrichedMessage:
    """One incoming message plus all context needed by later routing stages."""

    message: Row
    message_id: str
    user_id: str
    conversation_type: str
    group_id: str
    business_id: str
    sender_user_id: str
    created_at: str
    message_text: str
    media_type: str
    media_id: str
    user_profile: UserProfileSummary
    group: Row | None
    group_engagement: GroupEngagementSummary | None
    business: Row | None
    business_relationship: BusinessRelationshipSummary | None
    sender_familiarity: SenderFamiliaritySummary | None
    sender_info: dict[str, str]
    recent_user_history: tuple[Row, ...]
    related_group_history: tuple[Row, ...]
    related_business_history: tuple[Row, ...]
    related_sender_history: tuple[Row, ...]
    media_reference: MediaReference | None
    stats: MessageStats


def enrich_message(
    message_row: Row,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
    recent_history_limit: int = 20,
) -> EnrichedMessage:
    """Attach user, sender, conversation, history, and media context to a row.

    Args:
        message_row: Raw row from ``messages.csv``.
        bundle: Loaded dataset bundle, used for resolving media paths.
        indexes: Precomputed dataset lookup indexes.
        recent_history_limit: Maximum number of recent user-history rows to attach.

    Returns:
        An :class:`EnrichedMessage` suitable for retrieval and later routing.
    """

    message_id = _text(message_row.get("message_id"))
    user_id = _text(message_row.get("user_id"))
    group_id = _text(message_row.get("group_id"))
    business_id = _text(message_row.get("business_id"))
    sender_user_id = _text(message_row.get("sender_user_id"))
    created_at = _text(message_row.get("created_at"))
    message_text = _text(message_row.get("message_text"))
    media_type = _text(message_row.get("media_type"))
    media_id = _text(message_row.get("media_id"))

    user_profile = summarize_user_profile(user_id, indexes)
    group = indexes.groups_by_id.get(group_id) if group_id else None
    business = indexes.businesses_by_id.get(business_id) if business_id else None
    group_engagement = summarize_group_engagement(user_id, group_id, indexes)
    business_relationship = summarize_business_relationship(user_id, business_id, indexes)
    sender_familiarity = summarize_sender_familiarity(user_id, sender_user_id, indexes)
    recent_user_history = _recent_rows(
        indexes.historical_messages_by_user.get(user_id, []),
        limit=recent_history_limit,
    )
    related_group_history = tuple(indexes.historical_messages_by_group.get(group_id, []))
    related_business_history = tuple(
        indexes.historical_messages_by_business.get(business_id, [])
    )
    related_sender_history = tuple(
        indexes.historical_messages_by_sender.get(sender_user_id, [])
    )

    return EnrichedMessage(
        message=dict(message_row),
        message_id=message_id,
        user_id=user_id,
        conversation_type=_text(message_row.get("conversation_type")),
        group_id=group_id,
        business_id=business_id,
        sender_user_id=sender_user_id,
        created_at=created_at,
        message_text=message_text,
        media_type=media_type,
        media_id=media_id,
        user_profile=user_profile,
        group=group,
        group_engagement=group_engagement,
        business=business,
        business_relationship=business_relationship,
        sender_familiarity=sender_familiarity,
        sender_info=_sender_info(sender_user_id, group, business),
        recent_user_history=recent_user_history,
        related_group_history=related_group_history,
        related_business_history=related_business_history,
        related_sender_history=related_sender_history,
        media_reference=_resolve_media_reference(media_type, media_id, bundle, indexes),
        stats=_message_stats(message_row, message_text, created_at, user_profile.quiet_hours),
    )


def _resolve_media_reference(
    media_type: str,
    media_id: str,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
) -> MediaReference | None:
    """Resolve media ID to path metadata without analyzing the file."""

    if not media_type or not media_id:
        return None

    media_row = (
        indexes.images_by_id.get(media_id)
        if media_type == "image"
        else indexes.voice_notes_by_id.get(media_id)
    )
    if media_row is None:
        return None

    relative_path = _text(media_row.get("file_path"))
    absolute_path = bundle.dataset_dir / relative_path
    return MediaReference(
        media_type=media_type,
        media_id=media_id,
        relative_path=relative_path,
        absolute_path=absolute_path,
        exists=absolute_path.is_file(),
    )


def _message_stats(
    message_row: Row, message_text: str, created_at: str, quiet_hours: str
) -> MessageStats:
    """Extract deterministic message features without classifying the message."""

    direct_mentions = tuple(sorted(set(re.findall(r"@u_\d+", message_text))))
    created_hour = _created_hour(created_at)
    return MessageStats(
        text_length=len(message_text),
        word_count=len(re.findall(r"\w+", message_text)),
        forwarded_count=_to_int(message_row.get("forwarded_count")),
        has_direct_mention=bool(direct_mentions),
        direct_mentions=direct_mentions,
        contains_url_like_text=bool(
            re.search(r"\b(?:https?://|www\.|[a-z0-9-]+\.[a-z]{2,})\b", message_text, re.I)
        ),
        created_hour=created_hour,
        in_quiet_hours=is_in_quiet_hours(created_at, quiet_hours),
        lexical_tags=tuple(_lexical_tags(message_text)),
    )


def _sender_info(
    sender_user_id: str, group: Row | None, business: Row | None
) -> dict[str, str]:
    """Return compact sender facts for later modules."""

    if business:
        return {
            "sender_kind": "business",
            "business_id": _text(business.get("business_id")),
            "display_name": _text(business.get("display_name")),
            "brand_name": _text(business.get("brand_name")),
            "category": _text(business.get("category")),
            "verified": _text(business.get("verified")),
        }
    if group:
        return {
            "sender_kind": "group_member",
            "sender_user_id": sender_user_id,
            "group_id": _text(group.get("group_id")),
            "group_name": _text(group.get("group_name")),
            "group_type": _text(group.get("group_type")),
        }
    return {"sender_kind": "user", "sender_user_id": sender_user_id}


def _recent_rows(rows: list[Row], limit: int) -> tuple[Row, ...]:
    """Return the most recent rows by ``created_at`` string."""

    return tuple(sorted(rows, key=lambda row: _text(row.get("created_at")), reverse=True)[:limit])


def _lexical_tags(text: str) -> list[str]:
    """Extract broad lexical tags useful for deterministic retrieval."""

    lowered = text.lower()
    tag_terms = {
        "payment": ("pay", "payment", "fee", "refund", "upi", "qr", "otp", "card"),
        "urgent": ("urgent", "immediately", "today", "now", "deadline", "before", "expire"),
        "event": ("meeting", "trip", "bus", "appointment", "form", "tomorrow", "schedule"),
        "promotion": ("sale", "offer", "discount", "deal", "limited", "benefit"),
        "forward": ("forward", "share", "send to", "do not ignore"),
        "greeting": ("good morning", "good night", "happy", "hope"),
        "safety": ("otp", "login code", "password", "blocked", "verify", "token"),
    }
    return [tag for tag, terms in tag_terms.items() if any(term in lowered for term in terms)]


def _created_hour(created_at: str) -> int | None:
    """Extract the hour from a dataset timestamp."""

    try:
        return datetime.strptime(created_at, "%Y-%m-%d %H:%M").hour
    except ValueError:
        return None


def _to_int(value: object) -> int:
    """Convert a CSV scalar to int, treating blanks as zero."""

    text = str(value or "").strip()
    if not text:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def _text(value: object) -> str:
    """Convert a CSV scalar to a normalized string."""

    return str(value or "").strip()
