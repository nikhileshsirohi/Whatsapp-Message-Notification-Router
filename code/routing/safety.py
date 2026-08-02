"""Deterministic safety and abuse checks for incoming messages."""

from __future__ import annotations

from dataclasses import dataclass
import re

from context.enricher import EnrichedMessage
from context.retrieval import HistoricalEvidence


@dataclass(frozen=True)
class SafetySignal:
    """A single triggered safety rule."""

    name: str
    severity: str
    score: float
    description: str


@dataclass(frozen=True)
class SafetyAssessment:
    """Structured safety result consumed by classifier and policy modules."""

    risk_level: str
    risk_score: float
    signals: tuple[SafetySignal, ...]
    override_action: str | None = None
    override_message_type: str | None = None

    @property
    def has_override(self) -> bool:
        """Return whether safety should override normal routing."""

        return self.override_action is not None


def assess_safety(
    enriched: EnrichedMessage,
    evidence: tuple[HistoricalEvidence, ...] = (),
) -> SafetyAssessment:
    """Assess scam, spam, and suspicious-message risk using rules only."""

    text = enriched.message_text.lower()
    signals: list[SafetySignal] = []

    _check_otp_or_password(text, signals)
    _check_account_verification_phishing(text, signals)
    _check_suspicious_url(enriched, signals)
    _check_payment_risk(enriched, text, signals)
    _check_forwarding(enriched, text, signals)
    _check_business_metadata(enriched, text, signals)
    _check_repeated_promotions(enriched, evidence, text, signals)
    _check_prior_reports(enriched, evidence, signals)

    risk_score = round(min(sum(signal.score for signal in signals), 1.0), 3)
    risk_level = _risk_level(risk_score, signals)
    override_type = _override_message_type(signals, risk_level)
    override_action = "mute" if override_type in {"scam", "spam"} else None

    return SafetyAssessment(
        risk_level=risk_level,
        risk_score=risk_score,
        signals=tuple(signals),
        override_action=override_action,
        override_message_type=override_type,
    )


def _check_otp_or_password(text: str, signals: list[SafetySignal]) -> None:
    """Flag requests for OTPs, login codes, passwords, or verification codes."""

    secret_pattern = r"\b(?:otp|login code|password|six digit|6 digit|pin)\b"
    request_pattern = r"\b(?:reply|send|share|enter|confirm|verify|batao|daal)\b"
    if re.search(secret_pattern, text) and re.search(request_pattern, text):
        signals.append(
            SafetySignal(
                name="secret_request",
                severity="high",
                score=0.55,
                description="Message asks the user to share or enter sensitive credentials.",
            )
        )


def _check_suspicious_url(enriched: EnrichedMessage, signals: list[SafetySignal]) -> None:
    """Flag URL-like text, especially when it does not match a known business domain."""

    if _has_safe_link_context(enriched.message_text.lower()):
        return

    domains = _extract_domains(enriched.message_text)
    if not domains:
        return

    official_domain = _business_value(enriched, "official_domain")
    sender_domain = _business_value(enriched, "domain_used_by_sender")
    known_domains = {domain for domain in (official_domain, sender_domain) if domain}
    mismatched = [domain for domain in domains if known_domains and domain not in known_domains]

    if mismatched:
        signals.append(
            SafetySignal(
                name="suspicious_url_domain",
                severity="high",
                score=0.35,
                description=(
                    "Message contains a URL-like domain that does not match "
                    "sender metadata."
                ),
            )
        )
    elif not known_domains:
        signals.append(
            SafetySignal(
                name="unverified_url",
                severity="medium",
                score=0.18,
                description="Message contains a URL-like domain from an unverified context.",
            )
        )


def _check_payment_risk(
    enriched: EnrichedMessage, text: str, signals: list[SafetySignal]
) -> None:
    """Flag suspicious payment, refund, QR, and account-blocking requests."""

    payment_terms = (
        "pay",
        "payment",
        "fee",
        "refund",
        "wallet",
        "card",
        "upi",
        "qr",
        "token",
    )
    pressure_terms = (
        "immediately",
        "before midnight",
        "today",
        "blocked",
        "expire",
        "release",
        "penalty",
    )
    verification_terms = (
        "verify",
        "enter",
        "scan",
        "link",
        "bank details",
        "card details",
        "wallet details",
        "send screenshot",
    )

    if _has_safe_link_context(text):
        asks_for_verification = False
    else:
        asks_for_verification = any(term in text for term in verification_terms)

    has_payment = any(term in text for term in payment_terms)
    has_pressure = any(term in text for term in pressure_terms)
    domain_mismatch = any(signal.name == "suspicious_url_domain" for signal in signals)
    risky_non_business = (
        not _has_safe_link_context(text)
        and enriched.conversation_type != "business"
        and ("qr" in text or "link" in text or "screenshot" in text)
    )
    has_weak_trust = asks_for_verification or domain_mismatch or risky_non_business
    if has_payment and has_pressure and has_weak_trust:
        signals.append(
            SafetySignal(
                name="suspicious_payment_request",
                severity="high",
                score=0.4,
                description=(
                    "Payment-related request combines urgency with verification "
                    "or weak trust signals."
                ),
            )
        )


def _check_account_verification_phishing(
    text: str, signals: list[SafetySignal]
) -> None:
    """Flag account-blocking verification messages even without payment terms."""

    account_terms = ("account", "profile", "wallet", "workspace access")
    threat_terms = ("blocked", "locked", "restricted", "expire", "suspended")
    action_terms = ("verify", "login", "open", "link", "code", "otp", "pin")
    if (
        any(term in text for term in account_terms)
        and any(term in text for term in threat_terms)
        and any(term in text for term in action_terms)
    ):
        signals.append(
            SafetySignal(
                name="account_verification_phishing",
                severity="high",
                score=0.45,
                description="Account access threat asks for verification or login action.",
            )
        )


def _check_forwarding(
    enriched: EnrichedMessage, text: str, signals: list[SafetySignal]
) -> None:
    """Flag excessive forwards and chain-message language."""

    if enriched.stats.forwarded_count >= 6:
        signals.append(
            SafetySignal(
                name="excessive_forwarding",
                severity="medium",
                score=0.25,
                description="Message has a high forwarded count.",
            )
        )

    chain_terms = ("forward this", "send this to", "share with", "do not ignore")
    if any(term in text for term in chain_terms):
        signals.append(
            SafetySignal(
                name="forwarded_chain_language",
                severity="medium",
                score=0.25,
                description="Message uses chain-forward language.",
            )
        )

    reward_terms = ("claim", "reward", "voucher", "selected", "benefit approval")
    if enriched.stats.forwarded_count >= 6 and any(term in text for term in reward_terms):
        signals.append(
            SafetySignal(
                name="forwarded_reward_spam",
                severity="medium",
                score=0.2,
                description="Highly forwarded message uses reward or claim language.",
            )
        )


def _check_business_metadata(
    enriched: EnrichedMessage, text: str, signals: list[SafetySignal]
) -> None:
    """Flag risky business-account metadata."""

    if not enriched.business:
        return

    official_domain = _business_value(enriched, "official_domain")
    sender_domain = _business_value(enriched, "domain_used_by_sender")
    if official_domain and sender_domain and official_domain != sender_domain:
        verified = _is_verified_business(enriched)
        promotional_tracking_context = verified and _is_promotion_like(text) and (
            "unsubscribe" in text or "in the app" in text or "tap below" in text
        )
        if promotional_tracking_context:
            return
        signals.append(
            SafetySignal(
                name="business_domain_mismatch",
                severity="high",
                score=0.35,
                description="Business sender domain does not match the official domain.",
            )
        )

    report_count = _to_int(enriched.business.get("user_reports_30d"))
    if report_count >= 10:
        signals.append(
            SafetySignal(
                name="previously_reported_business",
                severity="medium",
                score=0.25,
                description="Business has elevated recent user reports.",
            )
        )

    if not _is_verified_business(enriched) and report_count >= 5:
        signals.append(
            SafetySignal(
                name="unverified_reported_business",
                severity="high",
                score=0.35,
                description="Business is unverified and has recent reports.",
            )
        )


def _check_repeated_promotions(
    enriched: EnrichedMessage,
    evidence: tuple[HistoricalEvidence, ...],
    text: str,
    signals: list[SafetySignal],
) -> None:
    """Flag promotions that appear unwanted or repeatedly dismissed."""

    promotion_terms = ("sale", "offer", "discount", "deal", "limited", "benefit")
    is_promotion_like = any(term in text for term in promotion_terms)
    dismissed_evidence = sum("user_dismissed" in item.reasons for item in evidence)
    muted_evidence = sum("muted_after_message" in item.reasons for item in evidence)
    opted_out = bool(enriched.business_relationship and enriched.business_relationship.opted_out)

    if is_promotion_like and (dismissed_evidence >= 2 or muted_evidence or opted_out):
        signals.append(
            SafetySignal(
                name="repeated_unwanted_promotion",
                severity="low",
                score=0.18,
                description="Promotion resembles prior dismissed or opted-out content.",
            )
        )


def _check_prior_reports(
    enriched: EnrichedMessage,
    evidence: tuple[HistoricalEvidence, ...],
    signals: list[SafetySignal],
) -> None:
    """Flag messages with reported historical evidence."""

    text = enriched.message_text.lower()
    has_current_risk = (
        enriched.stats.contains_url_like_text
        or bool(re.search(r"\b(?:otp|password|pin|bank details|wallet|verify)\b", text))
        or bool(re.search(r"\b(?:pay|payment|refund|fee|qr|token)\b", text))
    )
    report_count = sum("user_reported" in item.reasons for item in evidence)
    if report_count and has_current_risk:
        signals.append(
            SafetySignal(
                name="similar_message_reported",
                severity="high",
                score=min(0.4, 0.22 * report_count),
                description="Relevant historical messages were reported by the user.",
            )
        )

    if (
        enriched.sender_familiarity
        and enriched.sender_familiarity.familiarity_level == "risky"
        and has_current_risk
    ):
        signals.append(
            SafetySignal(
                name="risky_sender_history",
                severity="high",
                score=0.35,
                description="The sender has prior reported interactions with this user.",
            )
        )


def _override_message_type(signals: list[SafetySignal], risk_level: str) -> str | None:
    """Choose a safety override message type when risk is high enough."""

    signal_names = {signal.name for signal in signals}
    if risk_level == "high" and (
        "secret_request" in signal_names
        or "account_verification_phishing" in signal_names
        or "suspicious_payment_request" in signal_names
        or "suspicious_url_domain" in signal_names
        or "business_domain_mismatch" in signal_names
    ):
        return "scam"
    if risk_level in {"medium", "high"} and (
        "excessive_forwarding" in signal_names
        or "forwarded_chain_language" in signal_names
        or "forwarded_reward_spam" in signal_names
        or "repeated_unwanted_promotion" in signal_names
    ):
        return "spam"
    return None


def _risk_level(risk_score: float, signals: list[SafetySignal]) -> str:
    """Convert safety score and severities into a risk label."""

    if any(signal.severity == "high" for signal in signals) and risk_score >= 0.45:
        return "high"
    if risk_score >= 0.3:
        return "medium"
    if risk_score > 0:
        return "low"
    return "none"


def _extract_domains(text: str) -> set[str]:
    """Extract simple URL-like domains from message text."""

    domains = set()
    for match in re.findall(r"\b(?:https?://|www\.)?([a-z0-9-]+\.[a-z]{2,})\b", text, re.I):
        domains.add(match.lower().removeprefix("www."))
    return domains


def _has_safe_link_context(text: str) -> bool:
    """Return whether link language is explicitly warning users not to use links."""

    safe_phrases = (
        "don't use any payment link",
        "do not use any payment link",
        "dont use any payment link",
        "no payment or otp is required",
        "no payment is required",
        "no otp is required",
        "share pickup code only after courier arrives",
    )
    return any(phrase in text for phrase in safe_phrases)


def _is_promotion_like(text: str) -> bool:
    """Return whether text is a verified-business promotion rather than account risk."""

    terms = (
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
    )
    return any(term in text for term in terms)


def _business_value(enriched: EnrichedMessage, key: str) -> str:
    """Return a normalized business metadata value."""

    if not enriched.business:
        return ""
    return str(enriched.business.get(key, "") or "").strip().lower()


def _is_verified_business(enriched: EnrichedMessage) -> bool:
    """Return whether the current business is marked verified."""

    return _business_value(enriched, "verified") == "1"


def _to_int(value: object) -> int:
    """Convert CSV scalar to int, treating blanks as zero."""

    text = str(value or "").strip()
    if not text:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0
