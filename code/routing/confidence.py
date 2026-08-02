"""Confidence calibration for deterministic routing decisions."""

from __future__ import annotations

from context.enricher import EnrichedMessage
from context.retrieval import HistoricalEvidence
from routing.classifier import ClassificationResult
from routing.policy import RoutingDecision
from routing.safety import SafetyAssessment


def calculate_confidence(
    enriched: EnrichedMessage,
    decision: RoutingDecision,
    classification: ClassificationResult,
    safety: SafetyAssessment,
    evidence: tuple[HistoricalEvidence, ...] = (),
) -> float:
    """Calculate a calibrated confidence score between 0 and 1.

    The score rewards strong rule agreement, personalization, safety certainty,
    and relevant historical evidence. It penalizes ambiguity and incomplete
    media understanding. The result is capped below 1.0 for calibration.
    """

    confidence = 0.58
    confidence += min(0.12, 0.025 * len(classification.matched_rules))
    confidence += min(0.1, 0.02 * len(decision.matched_rules))
    confidence += min(0.09, 0.03 * len(evidence))

    if safety.risk_level == "high" and safety.override_message_type == classification.message_type:
        confidence += 0.12
    elif safety.risk_level in {"medium", "high"}:
        confidence += 0.04

    if _has_strong_personalization(enriched):
        confidence += 0.07

    if classification.ambiguous:
        confidence -= 0.1
    if classification.message_type == "unknown":
        confidence -= 0.12
    if enriched.media_type and not enriched.message_text:
        confidence -= 0.08
    if abs(decision.priority_score) < 0.4:
        confidence -= 0.06

    return round(max(0.45, min(0.97, confidence)), 3)


def _has_strong_personalization(enriched: EnrichedMessage) -> bool:
    """Return whether the enriched message has useful personalization context."""

    if enriched.business_relationship and enriched.business_relationship.relationship_strength in {
        "strong",
        "opted_out",
    }:
        return True
    if enriched.group_engagement and enriched.group_engagement.engagement_level in {
        "high",
        "low",
    }:
        return True
    if enriched.sender_familiarity and enriched.sender_familiarity.familiarity_level in {
        "familiar",
        "risky",
    }:
        return True
    return enriched.user_profile.notification_tolerance in {"low", "high"}
