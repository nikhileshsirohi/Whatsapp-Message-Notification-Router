"""Deterministic retrieval for historical message evidence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import re

from context.enricher import EnrichedMessage
from schemas import DatasetIndexes, Row


@dataclass(frozen=True)
class HistoricalEvidence:
    """A ranked historical message selected as evidence."""

    message_id: str
    score: float
    reasons: tuple[str, ...]
    message: Row
    event: Row | None


def retrieve_evidence(
    enriched: EnrichedMessage,
    indexes: DatasetIndexes,
    limit: int = 3,
) -> tuple[HistoricalEvidence, ...]:
    """Retrieve top historical evidence using deterministic ranking.

    The interface deliberately returns structured evidence rather than raw IDs
    so a future semantic or embedding-backed retriever can preserve the same
    contract while improving the score calculation.

    Args:
        enriched: Fully enriched incoming message.
        indexes: Dataset lookup indexes.
        limit: Maximum number of evidence messages to return.

    Returns:
        Ranked evidence messages, limited to 1-3 by caller request.
    """

    candidates = _candidate_rows(enriched, indexes)
    scored = []
    for candidate in candidates:
        evidence = _score_candidate(enriched, candidate, indexes)
        if _is_meaningful_evidence(evidence):
            scored.append(evidence)
    scored.sort(key=lambda item: (item.score, item.message_id), reverse=True)
    return tuple(scored[: max(0, min(limit, 3))])


def _candidate_rows(enriched: EnrichedMessage, indexes: DatasetIndexes) -> list[Row]:
    """Collect deterministic candidate rows from relevant history indexes."""

    candidates: dict[str, Row] = {}
    candidate_groups = [
        enriched.recent_user_history,
        enriched.related_group_history,
        enriched.related_business_history,
        enriched.related_sender_history,
    ]
    if enriched.user_id:
        candidate_groups.append(
            tuple(indexes.historical_messages_by_user.get(enriched.user_id, []))
        )

    for rows in candidate_groups:
        for row in rows:
            message_id = str(row.get("message_id", ""))
            if message_id:
                candidates[message_id] = row
    return list(candidates.values())


def _score_candidate(
    enriched: EnrichedMessage, candidate: Row, indexes: DatasetIndexes
) -> HistoricalEvidence:
    """Score a candidate historical message against one enriched message."""

    score = 0.0
    reasons: list[str] = []
    event = indexes.events_by_message_id.get(str(candidate.get("message_id", "")))

    if _same_non_empty(candidate.get("user_id"), enriched.user_id):
        score += 1.0
        reasons.append("same_user")

    if _same_non_empty(candidate.get("business_id"), enriched.business_id):
        score += 3.0
        reasons.append("same_business")

    if _same_non_empty(candidate.get("group_id"), enriched.group_id):
        score += 2.5
        reasons.append("same_group")

    if _same_non_empty(candidate.get("sender_user_id"), enriched.sender_user_id):
        score += 2.0
        reasons.append("same_sender")

    if _same_non_empty(candidate.get("conversation_type"), enriched.conversation_type):
        score += 0.4
        reasons.append("same_conversation_type")

    if _same_non_empty(candidate.get("media_type"), enriched.media_type):
        score += 0.3
        reasons.append("same_media_type")

    tag_overlap = _tag_overlap(
        enriched.stats.lexical_tags,
        _lexical_tags(_text(candidate.get("message_text"))),
    )
    if tag_overlap:
        score += 0.8 * tag_overlap
        reasons.append("similar_lexical_tags")

    text_similarity = _token_similarity(enriched.message_text, _text(candidate.get("message_text")))
    if text_similarity >= 0.18:
        score += min(2.0, 4.0 * text_similarity)
        reasons.append("similar_text")

    recency_score = _recency_score(_text(candidate.get("created_at")), enriched.created_at)
    if recency_score:
        score += recency_score
        reasons.append("recent_history")

    if event and _same_non_empty(event.get("user_id"), enriched.user_id):
        event_score, event_reasons = _event_score(event)
        score += event_score
        reasons.extend(event_reasons)

    return HistoricalEvidence(
        message_id=_text(candidate.get("message_id")),
        score=round(score, 3),
        reasons=tuple(dict.fromkeys(reasons)),
        message=candidate,
        event=event,
    )


def _is_meaningful_evidence(evidence: HistoricalEvidence) -> bool:
    """Return whether evidence is strong enough to show in output."""

    anchor_reasons = {
        "same_business",
        "same_group",
        "same_sender",
        "similar_text",
        "similar_lexical_tags",
    }
    if not anchor_reasons.intersection(evidence.reasons):
        return False
    if evidence.score >= 4.6:
        return True
    strong_reaction = {"user_replied", "user_reported", "muted_after_message"}
    return evidence.score >= 3.8 and bool(strong_reaction.intersection(evidence.reasons))


def _event_score(event: Row) -> tuple[float, list[str]]:
    """Score user reaction signals for one historical message."""

    score = 0.0
    reasons: list[str] = []
    if _to_int(event.get("message_replied")):
        score += 0.9
        reasons.append("user_replied")
    if _to_int(event.get("message_opened")):
        score += 0.4
        reasons.append("user_opened")
    if _to_int(event.get("notification_dismissed")):
        score += 0.3
        reasons.append("user_dismissed")
    if _to_int(event.get("muted_after_message")):
        score += 0.5
        reasons.append("muted_after_message")
    if _to_int(event.get("message_reported")):
        score += 0.7
        reasons.append("user_reported")
    return score, reasons


def _recency_score(candidate_created_at: str, current_created_at: str) -> float:
    """Return a small score boost for recent historical messages."""

    candidate_dt = _parse_datetime(candidate_created_at)
    current_dt = _parse_datetime(current_created_at)
    if candidate_dt is None or current_dt is None:
        return 0.0

    age_days = abs((current_dt - candidate_dt).days)
    if age_days <= 7:
        return 0.8
    if age_days <= 30:
        return 0.5
    if age_days <= 90:
        return 0.2
    return 0.0


def _token_similarity(left: str, right: str) -> float:
    """Compute lightweight token Jaccard similarity."""

    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _tokens(text: str) -> set[str]:
    """Tokenize message text for deterministic similarity."""

    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "this",
        "to",
        "with",
        "you",
        "your",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in stopwords
    }


def _lexical_tags(text: str) -> tuple[str, ...]:
    """Extract broad tags compatible with enrichment stats."""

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
    return tuple(tag for tag, terms in tag_terms.items() if any(term in lowered for term in terms))


def _tag_overlap(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    """Count overlapping lexical tags."""

    return len(set(left) & set(right))


def _same_non_empty(left: object, right: object) -> bool:
    """Return whether two values are equal and not blank."""

    left_text = _text(left)
    return bool(left_text) and left_text == _text(right)


def _parse_datetime(value: str) -> datetime | None:
    """Parse dataset timestamps, returning None for malformed values."""

    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M")
    except ValueError:
        return None


def _to_int(value: object) -> int:
    """Convert a CSV scalar to int, treating blanks as zero."""

    text = str(value or "").strip()
    if not text:
        return 0
    try:
        return math.floor(float(text))
    except ValueError:
        return 0


def _text(value: object) -> str:
    """Convert a CSV scalar to a normalized string."""

    return str(value or "").strip()
