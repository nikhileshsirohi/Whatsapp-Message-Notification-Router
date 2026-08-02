"""Rule-based message type classification."""

from __future__ import annotations

from dataclasses import dataclass
import re

from context.enricher import EnrichedMessage
from context.retrieval import HistoricalEvidence
from routing.safety import SafetyAssessment


ALLOWED_MESSAGE_TYPES = {
    "personal",
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
}


@dataclass(frozen=True)
class ClassificationResult:
    """Deterministic message classification result."""

    message_type: str
    score: float
    matched_rules: tuple[str, ...]
    ambiguous: bool


def classify_message(
    enriched: EnrichedMessage,
    safety: SafetyAssessment,
    evidence: tuple[HistoricalEvidence, ...] = (),
) -> ClassificationResult:
    """Classify a message into one allowed message type using rules only."""

    if safety.override_message_type:
        return ClassificationResult(
            message_type=safety.override_message_type,
            score=0.9,
            matched_rules=tuple(signal.name for signal in safety.signals),
            ambiguous=False,
        )

    text = enriched.message_text.lower()
    scores: dict[str, float] = {message_type: 0.0 for message_type in ALLOWED_MESSAGE_TYPES}
    rules: dict[str, list[str]] = {message_type: [] for message_type in ALLOWED_MESSAGE_TYPES}

    _score_conversation_context(enriched, scores, rules)
    _score_text_patterns(enriched, text, scores, rules)
    _score_business_context(enriched, text, scores, rules)
    _score_group_context(enriched, text, scores, rules)
    _score_evidence(evidence, scores, rules)

    message_type, score = max(scores.items(), key=lambda item: item[1])
    if score <= 0:
        return ClassificationResult("unknown", 0.45, ("no_strong_rule",), True)

    sorted_scores = sorted(scores.values(), reverse=True)
    ambiguous = len(sorted_scores) > 1 and sorted_scores[0] - sorted_scores[1] < 0.75
    return ClassificationResult(
        message_type=message_type,
        score=round(min(0.95, 0.5 + (score / 8.0)), 3),
        matched_rules=tuple(rules[message_type]),
        ambiguous=ambiguous,
    )


def _score_conversation_context(
    enriched: EnrichedMessage, scores: dict[str, float], rules: dict[str, list[str]]
) -> None:
    """Score broad type hints from conversation metadata."""

    if enriched.conversation_type == "personal":
        _add(scores, rules, "personal", 1.4, "personal_conversation")
    direct_user_mention = f"@{enriched.user_id}" in enriched.stats.direct_mentions
    if enriched.stats.has_direct_mention and direct_user_mention:
        _add(scores, rules, "personal", 1.2, "direct_user_mention")
        _add(scores, rules, "urgent", 0.8, "direct_user_mention")
    if enriched.stats.forwarded_count >= 3:
        _add(scores, rules, "forward", 1.3, "forwarded_count")


def _score_text_patterns(
    enriched: EnrichedMessage,
    text: str,
    scores: dict[str, float],
    rules: dict[str, list[str]],
) -> None:
    """Score keyword and phrase patterns."""

    if _has_any(text, ("urgent", "immediately", "asap", "now", "expire", "blocked")):
        _add(scores, rules, "urgent", 1.5, "urgent_language")
    if _has_any(text, ("today", "tonight", "before", "deadline", "by 5", "by 6", "eod")):
        _add(scores, rules, "urgent", 1.0, "same_day_or_deadline")
    if _has_any(text, ("pay", "payment", "refund", "fee", "card", "upi", "qr", "wallet")):
        _add(scores, rules, "payment", 1.5, "payment_terms")
    if _has_any(text, ("meeting", "appointment", "trip", "bus", "schedule", "form", "class")):
        _add(scores, rules, "event", 1.2, "event_terms")
    if _has_any(text, ("sale", "offer", "discount", "deal", "limited", "benefit", "promo")):
        _add(scores, rules, "promotion", 1.5, "promotion_terms")
    if _has_any(text, ("good morning", "good night", "happy birthday", "congrats", "wishes")):
        _add(scores, rules, "greeting", 1.6, "greeting_terms")
    if _has_any(text, ("forward this", "send this to", "share with", "do not ignore")):
        _add(scores, rules, "forward", 1.7, "chain_forward_terms")
    if re.search(r"\b(call|reply|confirm|send|join|collect|bring|come)\b", text):
        _add(scores, rules, "personal", 0.8, "asks_for_response_or_action")
    if enriched.media_type and not enriched.message_text:
        _add(scores, rules, "unknown", 0.8, "media_without_extracted_text")


def _score_business_context(
    enriched: EnrichedMessage,
    text: str,
    scores: dict[str, float],
    rules: dict[str, list[str]],
) -> None:
    """Score business categories and relationship signals."""

    if not enriched.business:
        return

    category = str(enriched.business.get("category", "")).lower()
    if _has_any(category, ("delivery", "bank", "health", "ride", "travel", "ticket")):
        _add(scores, rules, "business_update", 1.0, "business_category_update")
    if _has_any(category, ("fashion", "ecommerce", "shopping")):
        _add(scores, rules, "promotion", 0.7, "shopping_business_category")
    if _has_any(text, ("order", "delivery", "pickup", "route", "appointment", "booking")):
        _add(scores, rules, "business_update", 1.2, "transaction_update_terms")
    if enriched.business_relationship:
        relationship = enriched.business_relationship.relationship_strength
        if relationship == "strong":
            _add(scores, rules, "business_update", 0.7, "strong_business_relationship")
        if relationship == "opted_out":
            _add(scores, rules, "promotion", 0.8, "promotion_opt_out_context")


def _score_group_context(
    enriched: EnrichedMessage,
    text: str,
    scores: dict[str, float],
    rules: dict[str, list[str]],
) -> None:
    """Score group type context such as school, work, family, or society."""

    if not enriched.group:
        return

    group_type = str(enriched.group.get("group_type", "")).lower()
    if group_type in {"school_group", "work", "society"}:
        _add(scores, rules, "event", 0.8, "operational_group_type")
    if group_type == "family":
        _add(scores, rules, "personal", 0.5, "family_group_context")
    if group_type == "work" and _has_any(text, ("review", "client", "prod", "deploy", "eod")):
        _add(scores, rules, "urgent", 1.0, "work_deadline_context")
    if group_type == "school_group" and _has_any(text, ("bus", "child", "teacher", "trip")):
        _add(scores, rules, "event", 1.1, "school_operational_context")


def _score_evidence(
    evidence: tuple[HistoricalEvidence, ...],
    scores: dict[str, float],
    rules: dict[str, list[str]],
) -> None:
    """Score weak type hints from deterministic evidence reasons."""

    if not evidence:
        return
    if any("user_reported" in item.reasons for item in evidence):
        _add(scores, rules, "spam", 0.7, "reported_historical_evidence")
    if sum("user_dismissed" in item.reasons for item in evidence) >= 2:
        _add(scores, rules, "promotion", 0.4, "dismissed_historical_evidence")


def _add(
    scores: dict[str, float],
    rules: dict[str, list[str]],
    message_type: str,
    amount: float,
    rule: str,
) -> None:
    """Add score and record a matched rule."""

    scores[message_type] += amount
    rules[message_type].append(rule)


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    """Return whether any term appears in text."""

    return any(term in text for term in terms)
