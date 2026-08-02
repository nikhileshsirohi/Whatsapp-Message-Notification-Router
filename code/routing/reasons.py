"""Human-readable deterministic reason generation."""

from __future__ import annotations

from context.enricher import EnrichedMessage
from context.retrieval import HistoricalEvidence
from routing.classifier import ClassificationResult
from routing.policy import RoutingDecision
from routing.safety import SafetyAssessment


def generate_reason(
    enriched: EnrichedMessage,
    decision: RoutingDecision,
    classification: ClassificationResult,
    safety: SafetyAssessment,
    evidence: tuple[HistoricalEvidence, ...] = (),
) -> str:
    """Generate a concise explanation for the routing decision."""

    if safety.override_message_type == "scam":
        if _has_signal(safety, "secret_request"):
            return "Potential phishing attempt requesting OTP or login credentials."
        if _has_signal(safety, "suspicious_payment_request"):
            return "Suspicious payment request with urgency or weak trust signals."
        if _has_signal(safety, "business_domain_mismatch"):
            return "Potential scam from a business sender with mismatched domain metadata."
        return "Potential scam based on safety and trust signals."

    if safety.override_message_type == "spam":
        if _has_signal(safety, "repeated_unwanted_promotion"):
            return "Repeated promotional messages were previously dismissed or opted out."
        if _has_signal(safety, "forwarded_chain_language"):
            return "Forwarded chain message with low personal value."
        return "Spam-like message based on forwarding or prior negative signals."

    message_type = classification.message_type
    if decision.action == "notify":
        return _notify_reason(enriched, message_type)
    if decision.action == "mute":
        return _mute_reason(enriched, message_type, evidence)
    return _digest_reason(enriched, message_type)


def _notify_reason(enriched: EnrichedMessage, message_type: str) -> str:
    """Reason for notify decisions."""

    group_type = _group_type(enriched)
    if message_type == "urgent" and group_type == "school_group":
        return "Urgent school announcement during active hours."
    if message_type == "urgent" and group_type == "work":
        return "Work message has a direct deadline or operational dependency."
    if message_type == "urgent":
        return "Time-sensitive message likely needs immediate attention."
    if message_type == "event" and group_type == "school_group":
        return "School event update is relevant to the user."
    if message_type == "business_update" and _strong_business(enriched):
        return "Trusted business update related to recent user activity."
    if message_type == "payment" and _strong_business(enriched):
        return "Payment-related update from a known business relationship."
    if message_type == "personal":
        return "Personal message asks for the user's attention or response."
    return "Message has enough urgency and relevance to notify now."


def _digest_reason(enriched: EnrichedMessage, message_type: str) -> str:
    """Reason for digest decisions."""

    if _has_negative_urgency(enriched.message_text.lower()):
        return "Message explicitly says it is not urgent and can be read later."
    if enriched.stats.in_quiet_hours:
        return "Useful message received during quiet hours and can wait."
    if message_type == "promotion":
        if enriched.business_relationship and enriched.business_relationship.allows_promotions:
            return "Promotion matches an opted-in business but is not urgent."
        return "Promotional message can be reviewed later."
    if message_type == "greeting":
        return "Harmless greeting does not require an immediate notification."
    if message_type == "event":
        return "Useful event information without immediate urgency."
    if message_type == "business_update":
        return "Legitimate business update that can be batched for later."
    if message_type == "personal":
        return "Personal message appears safe but not time-sensitive."
    if message_type == "forward":
        return "Forwarded content is low priority but not clearly unsafe."
    return "Message is safe but lacks strong immediate-notification signals."


def _mute_reason(
    enriched: EnrichedMessage,
    message_type: str,
    evidence: tuple[HistoricalEvidence, ...],
) -> str:
    """Reason for mute decisions."""

    if message_type == "promotion":
        if enriched.business_relationship and enriched.business_relationship.opted_out:
            return "Promotional business message from an opted-out relationship."
        if any("user_dismissed" in item.reasons for item in evidence):
            return "Promotional pattern has prior dismissal evidence."
        return "Low-value promotional message for this user."
    if message_type == "forward":
        return "Forwarded chain-style message is low value."
    if message_type == "greeting":
        return "Muted or low-engagement context makes this greeting low priority."
    if message_type == "unknown":
        return "Insufficient context and weak relevance signals."
    return "Message has low relevance or negative personalization signals."


def _has_signal(safety: SafetyAssessment, name: str) -> bool:
    """Return whether a safety signal was triggered."""

    return any(signal.name == name for signal in safety.signals)


def _group_type(enriched: EnrichedMessage) -> str:
    """Return normalized group type."""

    if not enriched.group:
        return ""
    return str(enriched.group.get("group_type", "")).lower()


def _strong_business(enriched: EnrichedMessage) -> bool:
    """Return whether the message has a strong user-business relationship."""

    return bool(
        enriched.business_relationship
        and enriched.business_relationship.relationship_strength == "strong"
    )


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
