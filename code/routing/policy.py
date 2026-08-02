"""Deterministic notify/digest/mute routing policy."""

from __future__ import annotations

from dataclasses import dataclass

from context.enricher import EnrichedMessage
from context.retrieval import HistoricalEvidence
from routing.classifier import ClassificationResult
from routing.safety import SafetyAssessment


@dataclass(frozen=True)
class RoutingDecision:
    """Final deterministic routing decision before confidence/reason generation."""

    action: str
    priority_score: float
    matched_rules: tuple[str, ...]


def route_message(
    enriched: EnrichedMessage,
    classification: ClassificationResult,
    safety: SafetyAssessment,
    evidence: tuple[HistoricalEvidence, ...] = (),
) -> RoutingDecision:
    """Choose notify, digest, or mute using deterministic policy rules."""

    if safety.has_override:
        return RoutingDecision(
            action=safety.override_action or "mute",
            priority_score=-2.0,
            matched_rules=tuple(signal.name for signal in safety.signals),
        )

    score = 0.0
    rules: list[str] = []
    message_type = classification.message_type

    score += _type_priority(message_type, rules)
    score += _conversation_priority(enriched, message_type, rules)
    score += _personalization_priority(enriched, message_type, rules)
    score += _history_priority(evidence, rules)
    score += _safety_penalty(safety, rules)

    has_negative_urgency = _has_negative_urgency(enriched.message_text.lower())
    if has_negative_urgency:
        score -= 1.1
        rules.append("negative_urgency_penalty")

    if enriched.stats.in_quiet_hours and message_type not in {"urgent", "scam"}:
        score -= 1.0
        rules.append("quiet_hours_penalty")

    if enriched.group_engagement and enriched.group_engagement.group_muted_by_user:
        if message_type in {"promotion", "greeting", "forward", "unknown"}:
            score -= 1.2
            rules.append("muted_group_low_value_penalty")
        elif message_type != "urgent":
            score -= 0.5
            rules.append("muted_group_penalty")

    action = _action_from_score(score, message_type, enriched, has_negative_urgency)
    return RoutingDecision(
        action=action,
        priority_score=round(score, 3),
        matched_rules=tuple(dict.fromkeys(rules)),
    )


def _type_priority(message_type: str, rules: list[str]) -> float:
    """Base priority by message type."""

    weights = {
        "urgent": 2.3,
        "payment": 1.0,
        "business_update": 0.9,
        "event": 0.9,
        "personal": 0.7,
        "greeting": -0.4,
        "promotion": -0.7,
        "forward": -1.0,
        "spam": -2.0,
        "scam": -3.0,
        "unknown": -0.4,
    }
    rules.append(f"type_{message_type}")
    return weights.get(message_type, -0.4)


def _conversation_priority(
    enriched: EnrichedMessage, message_type: str, rules: list[str]
) -> float:
    """Adjust priority using conversation, group, and business context."""

    score = 0.0
    direct_user_mention = f"@{enriched.user_id}" in enriched.stats.direct_mentions
    if enriched.stats.has_direct_mention and direct_user_mention:
        score += 1.2
        rules.append("direct_mention_boost")
    if enriched.group:
        group_type = str(enriched.group.get("group_type", "")).lower()
        if group_type in {"school_group", "work", "college_faculty"} and message_type in {
            "urgent",
            "event",
        }:
            score += 0.9
            rules.append("school_or_work_operational_boost")
        if group_type == "society" and message_type in {"urgent", "event", "payment"}:
            score += 0.4
            rules.append("society_operational_boost")
        if group_type == "family" and message_type in {"personal", "urgent"}:
            score += 0.4
            rules.append("family_context_boost")
    if enriched.business and message_type == "business_update":
        verified = str(enriched.business.get("verified", "")) == "1"
        if verified:
            score += 0.4
            rules.append("verified_business_boost")
        if _has_operational_deadline(enriched.message_text.lower()):
            score += 0.5
            rules.append("business_operational_deadline_boost")
    if message_type == "urgent" and _has_operational_deadline(enriched.message_text.lower()):
        score += 0.5
        rules.append("explicit_operational_deadline_boost")
    return score


def _personalization_priority(
    enriched: EnrichedMessage, message_type: str, rules: list[str]
) -> float:
    """Adjust priority using user, group, business, and sender summaries."""

    score = 0.0
    if enriched.user_profile.notification_tolerance == "low":
        score -= 0.5
        rules.append("low_notification_tolerance_penalty")
    elif enriched.user_profile.notification_tolerance == "high":
        score += 0.2
        rules.append("high_notification_tolerance_boost")

    if enriched.group_engagement:
        if enriched.group_engagement.engagement_level == "high":
            score += 0.3
            rules.append("high_group_engagement_boost")
        elif enriched.group_engagement.engagement_level == "low":
            score -= 0.3
            rules.append("low_group_engagement_penalty")

    if enriched.business_relationship:
        relationship = enriched.business_relationship.relationship_strength
        if relationship == "strong" and message_type in {"business_update", "event", "payment"}:
            score += 0.8
            rules.append("strong_business_relationship_boost")
        if relationship == "opted_out" and message_type == "promotion":
            score -= 1.4
            rules.append("business_promotion_opt_out_penalty")
        elif message_type == "promotion" and enriched.business_relationship.allows_promotions:
            score += 0.3
            rules.append("business_promotion_opt_in_boost")

    if enriched.sender_familiarity:
        familiarity = enriched.sender_familiarity.familiarity_level
        if familiarity == "familiar" and message_type in {"personal", "urgent"}:
            score += 0.5
            rules.append("familiar_sender_boost")
        if familiarity == "risky":
            score -= 1.2
            rules.append("risky_sender_penalty")
    return score


def _history_priority(evidence: tuple[HistoricalEvidence, ...], rules: list[str]) -> float:
    """Adjust priority using historical engagement evidence."""

    score = 0.0
    if any("user_replied" in item.reasons for item in evidence):
        score += 0.25
        rules.append("historical_reply_boost")
    if any("user_opened" in item.reasons for item in evidence):
        score += 0.1
        rules.append("historical_open_boost")
    if sum("user_dismissed" in item.reasons for item in evidence) >= 2:
        score -= 0.3
        rules.append("historical_dismissal_penalty")
    if any("user_reported" in item.reasons for item in evidence):
        score -= 0.5
        rules.append("historical_report_penalty")
    return score


def _safety_penalty(safety: SafetyAssessment, rules: list[str]) -> float:
    """Apply non-override safety penalties."""

    if safety.risk_level == "medium":
        rules.append("medium_safety_risk_penalty")
        return -1.0
    if safety.risk_level == "low":
        rules.append("low_safety_risk_penalty")
        return -0.4
    return 0.0


def _action_from_score(
    score: float,
    message_type: str,
    enriched: EnrichedMessage,
    has_negative_urgency: bool,
) -> str:
    """Convert priority score into an allowed routing action."""

    if message_type in {"scam", "spam"}:
        return "mute"
    if has_negative_urgency and message_type in {"personal", "event", "greeting", "unknown"}:
        return "digest"
    if message_type == "business_update" and _is_feedback_request(enriched.message_text.lower()):
        return "digest"
    personal_operational = (
        enriched.conversation_type == "personal"
        and not has_negative_urgency
        and not enriched.stats.in_quiet_hours
        and _has_operational_deadline(enriched.message_text.lower())
    )
    operational = (
        not has_negative_urgency
        and not enriched.stats.in_quiet_hours
        and message_type in {"urgent", "personal", "event", "payment", "business_update"}
        and _has_operational_deadline(enriched.message_text.lower())
    )
    if personal_operational or operational:
        return "notify"
    if score >= 2.0:
        return "notify"
    if score <= -1.2:
        return "mute"
    return "digest"


def _has_negative_urgency(text: str) -> bool:
    """Return whether text explicitly says it can wait."""

    terms = (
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
    return any(term in text for term in terms)


def _has_operational_deadline(text: str) -> bool:
    """Return whether text describes a concrete near-term operational action."""

    action_terms = (
        "next 10 minutes",
        "next ten minutes",
        "10 mins",
        "10 min",
        "20 mins",
        "20 minutes",
        "closes in",
        "before 7",
        "before 6",
        "before 5",
        "by 5",
        "by 6",
        "by 7",
        "closes at",
        "leaves in",
        "leaving in",
        "this evening",
        "route status has changed",
        "status has changed",
        "delivery attempt is scheduled",
        "bus list closes",
        "field-trip list",
        "field trip",
        "portal locks",
        "call me now",
        "now if you can",
    )
    work_terms = (
        "client",
        "build",
        "failed",
        "escalation",
        "school",
        "bus",
        "gate",
        "clinic",
        "appointment",
        "outside",
        "specialist",
        "access",
        "package",
        "delivery",
        "driver",
        "arrival",
        "route",
        "field-trip",
        "field trip",
        "form",
        "forms",
        "portal",
        "maintenance",
        "fee",
        "payment",
    )
    return any(term in text for term in action_terms) and any(
        term in text for term in work_terms
    )


def _is_feedback_request(text: str) -> bool:
    """Return whether a business update is a low-urgency feedback request."""

    feedback_terms = ("feedback", "review", "survey")
    soft_terms = ("experience", "few minutes", "quick", "3-minute", "3 minute")
    return any(term in text for term in feedback_terms) and any(
        term in text for term in soft_terms
    )
