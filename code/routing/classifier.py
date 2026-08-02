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
    _apply_negative_urgency(text, scores, rules)
    _apply_promotion_urgency_penalty(enriched, text, scores, rules)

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

    if _has_any_word(
        text,
        ("urgent", "immediately", "asap", "expire", "blocked", "escalation"),
    ) or _has_immediate_now(text):
        _add(scores, rules, "urgent", 1.5, "urgent_language")
    if _has_any_word(text, ("today", "tonight", "before", "deadline", "eod")) or _has_any(
        text, ("by 5", "by 6")
    ):
        _add(scores, rules, "urgent", 1.0, "same_day_or_deadline")
    if _has_payment_terms(text):
        _add(scores, rules, "payment", 1.5, "payment_terms")
    if _has_any(text, ("feedback", "review", "survey")) and _has_any(
        text, ("quick", "experience", "few minutes", "3-minute", "3 minute")
    ):
        _add(scores, rules, "business_update", 1.2, "feedback_or_survey_request")
        scores["urgent"] = max(0.0, scores["urgent"] - 1.0)
        scores["payment"] = max(0.0, scores["payment"] - 1.2)
        rules["urgent"].append("feedback_not_urgent")
        rules["payment"].append("feedback_not_payment")
    if _has_any(
        text,
        (
            "meeting",
            "appointment",
            "trip",
            "bus",
            "schedule",
            "form",
            "forms",
            "class",
            "internship",
            "portal",
            "fire alarm",
            "elevator",
            "passport",
        ),
    ):
        _add(scores, rules, "event", 1.2, "event_terms")
    if _is_promotion_like(text):
        _add(scores, rules, "promotion", 1.5, "promotion_terms")
    if _has_any(text, ("good morning", "good night", "happy birthday", "congrats", "wishes")):
        _add(scores, rules, "greeting", 1.6, "greeting_terms")
    if _has_any(text, ("forward this", "send this to", "share with", "do not ignore")):
        _add(scores, rules, "forward", 1.7, "chain_forward_terms")
    if re.search(r"\b(call|reply|confirm|send|join|collect|bring|come|online)\b", text):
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
    if _has_any(category, ("fashion", "ecommerce", "shopping", "retail", "beauty")):
        _add(scores, rules, "promotion", 0.7, "shopping_business_category")
    if _has_any(text, ("order", "delivery", "pickup", "route", "appointment", "booking")):
        _add(scores, rules, "business_update", 1.2, "transaction_update_terms")
    if enriched.business_relationship:
        relationship = enriched.business_relationship.relationship_strength
        if relationship == "strong":
            _add(scores, rules, "business_update", 0.7, "strong_business_relationship")
        if relationship == "opted_out":
            _add(scores, rules, "promotion", 0.8, "promotion_opt_out_context")
        elif enriched.business_relationship.allows_promotions and _is_promotion_like(text):
            _add(scores, rules, "promotion", 0.8, "promotion_opt_in_context")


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
    if group_type in {"school_group", "work", "society", "college_faculty"}:
        _add(scores, rules, "event", 0.8, "operational_group_type")
    if group_type == "family":
        _add(scores, rules, "personal", 0.5, "family_group_context")
    if group_type == "work" and _has_any(
        text,
        ("review", "client", "prod", "deploy", "eod", "escalation", "failed"),
    ):
        _add(scores, rules, "urgent", 1.0, "work_deadline_context")
    if _has_any(text, ("escalation", "alert threshold", "failed jobs", "come online now")):
        _add(scores, rules, "urgent", 1.2, "operational_work_language")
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
    strong_negative = [
        item
        for item in evidence
        if item.score >= 5 and "user_reported" in item.reasons
    ]
    if strong_negative:
        _add(scores, rules, "spam", 0.7, "reported_historical_evidence")
    dismissed = [
        item
        for item in evidence
        if item.score >= 5 and "user_dismissed" in item.reasons
    ]
    if len(dismissed) >= 2:
        _add(scores, rules, "promotion", 0.4, "dismissed_historical_evidence")


def _apply_negative_urgency(
    text: str, scores: dict[str, float], rules: dict[str, list[str]]
) -> None:
    """Reduce urgency when the message explicitly says it can wait."""

    if _has_negative_urgency(text):
        scores["urgent"] = max(0.0, scores["urgent"] - 2.2)
        rules["urgent"].append("negative_urgency_penalty")
        if scores["personal"] > 0:
            _add(scores, rules, "personal", 0.4, "safe_personal_non_urgent")


def _apply_promotion_urgency_penalty(
    enriched: EnrichedMessage,
    text: str,
    scores: dict[str, float],
    rules: dict[str, list[str]],
) -> None:
    """Do not let promotional expiry language dominate message type."""

    category = str(enriched.business.get("category", "")).lower() if enriched.business else ""
    shopping_context = _has_any(
        category, ("fashion", "ecommerce", "shopping", "retail", "beauty", "travel", "food")
    )
    if _is_promotion_like(text) and (shopping_context or scores["promotion"] >= 1.5):
        if not _has_any(text, ("otp", "pin", "password", "bank details", "wallet details")):
            scores["urgent"] = max(0.0, scores["urgent"] - 2.4)
            scores["payment"] = max(0.0, scores["payment"] - 0.8)
            rules["urgent"].append("promotional_urgency_penalty")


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


def _has_any_word(text: str, terms: tuple[str, ...]) -> bool:
    """Return whether any single-word term appears as a word."""

    return any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms)


def _has_immediate_now(text: str) -> bool:
    """Return whether ``now`` is used as an immediate action cue."""

    if re.search(r"\b(?:call|reply|send|pay|join|come|open|verify|check|collect)\b.{0,30}\bnow\b", text):
        return True
    return bool(re.search(r"\bnow\b.{0,30}\b(?:please|urgent|immediately|asap)\b", text))


def _has_payment_terms(text: str) -> bool:
    """Return whether payment language is present without being explicitly negated."""

    if re.search(r"\bno\s+(?:payment|otp|fee)\b", text):
        return False
    return _has_any_word(text, ("pay", "payment", "refund", "fee", "card", "upi", "qr", "wallet"))


def _is_promotion_like(text: str) -> bool:
    """Return whether text contains promotional language."""

    if "offer letter" in text:
        return _has_any(text, ("sale", "discount", "deal", "limited", "benefit", "promo"))
    return _has_any(
        text,
        (
            "sale",
            "offer",
            "discount",
            "deal",
            "limited",
            "benefit",
            "promo",
            "% off",
            "unsubscribe",
            "marketing messages",
            "shopping benefit",
            "selected products",
            "let's connect",
            "pain points resonate",
            "helps simplify",
            "from rs",
            "per person",
            "shop the collection",
        ),
    )


def _has_negative_urgency(text: str) -> bool:
    """Return whether text explicitly downplays urgency."""

    negative_terms = (
        "no urgency",
        "no rush",
        "not urgent",
        "nothing urgent",
        "no pressure",
        "whenever convenient",
        "when free",
        "no need to reply",
        "don't call now",
        "do not call now",
        "read after",
    )
    return _has_any(text, negative_terms)
