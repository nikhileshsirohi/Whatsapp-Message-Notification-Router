"""Reusable personalization summaries for incoming messages."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

from schemas import DatasetIndexes, Row


@dataclass(frozen=True)
class UserProfileSummary:
    """Compact summary of a user's notification behavior."""

    user_id: str
    quiet_hours: str
    messages_opened_30d: int
    messages_replied_30d: int
    notifications_dismissed_30d: int
    messages_reported_30d: int
    open_rate_proxy: float
    reply_rate_proxy: float
    dismissal_rate_proxy: float
    report_rate_proxy: float
    notification_tolerance: str
    recent_notification_load_7d: int
    recent_dismissals_7d: int


@dataclass(frozen=True)
class GroupEngagementSummary:
    """Summary of a user's relationship with a group."""

    group_id: str
    user_id: str
    role: str
    group_muted_by_user: bool
    messages_sent_30d: int
    messages_read_30d: int
    replies_sent_30d: int
    notifications_dismissed_30d: int
    read_reply_score: float
    engagement_level: str


@dataclass(frozen=True)
class BusinessRelationshipSummary:
    """Summary of a user's relationship with a business account."""

    user_id: str
    business_id: str
    known_reason: str
    last_activity_at: str
    allows_promotions: bool | None
    opted_out: bool
    activity_count_180d: int
    messages_opened_30d: int
    messages_dismissed_30d: int
    messages_replied_30d: int
    relationship_strength: str
    engagement_score: float


@dataclass(frozen=True)
class SenderFamiliaritySummary:
    """Summary of prior interaction with a human sender."""

    user_id: str
    sender_user_id: str
    historical_message_count: int
    opened_count: int
    replied_count: int
    dismissed_count: int
    reported_count: int
    familiarity_level: str
    engagement_score: float


def summarize_user_profile(user_id: str, indexes: DatasetIndexes) -> UserProfileSummary:
    """Build a reusable behavior summary for one user."""

    user = indexes.users_by_id.get(user_id, {})
    opened = _to_int(user.get("messages_opened_30d"))
    replied = _to_int(user.get("messages_replied_30d"))
    dismissed = _to_int(user.get("notifications_dismissed_30d"))
    reported = _to_int(user.get("messages_reported_30d"))
    total_attention_events = max(opened + dismissed, 1)
    daily_summaries = indexes.daily_summaries_by_user.get(user_id, [])
    recent_daily_summaries = sorted(
        daily_summaries,
        key=lambda row: str(row.get("date", "")),
        reverse=True,
    )[:7]
    recent_load = sum(_to_int(row.get("notifications_sent")) for row in recent_daily_summaries)
    recent_dismissals = sum(
        _to_int(row.get("notifications_dismissed")) for row in recent_daily_summaries
    )
    dismissal_rate = _safe_div(dismissed, total_attention_events)
    report_rate = _safe_div(reported, max(opened + dismissed + reported, 1))

    return UserProfileSummary(
        user_id=user_id,
        quiet_hours=str(user.get("do_not_disturb_window", "")),
        messages_opened_30d=opened,
        messages_replied_30d=replied,
        notifications_dismissed_30d=dismissed,
        messages_reported_30d=reported,
        open_rate_proxy=_safe_div(opened, total_attention_events),
        reply_rate_proxy=_safe_div(replied, max(opened, 1)),
        dismissal_rate_proxy=dismissal_rate,
        report_rate_proxy=report_rate,
        notification_tolerance=_notification_tolerance(dismissal_rate, report_rate),
        recent_notification_load_7d=recent_load,
        recent_dismissals_7d=recent_dismissals,
    )


def summarize_group_engagement(
    user_id: str, group_id: str, indexes: DatasetIndexes
) -> GroupEngagementSummary | None:
    """Summarize how the user engages with a group."""

    if not group_id:
        return None

    membership = indexes.group_member_by_group_user.get((group_id, user_id))
    if not membership:
        return None

    sent = _to_int(membership.get("messages_sent_30d"))
    read = _to_int(membership.get("messages_read_30d"))
    replies = _to_int(membership.get("replies_sent_30d"))
    dismissed = _to_int(membership.get("notifications_dismissed_30d"))
    score = _safe_div(read + (2 * replies) + sent, max(read + dismissed + sent, 1))

    return GroupEngagementSummary(
        group_id=group_id,
        user_id=user_id,
        role=str(membership.get("role", "")),
        group_muted_by_user=_to_bool(membership.get("group_muted_by_user")),
        messages_sent_30d=sent,
        messages_read_30d=read,
        replies_sent_30d=replies,
        notifications_dismissed_30d=dismissed,
        read_reply_score=round(score, 3),
        engagement_level=_engagement_level(score, dismissed),
    )


def summarize_business_relationship(
    user_id: str, business_id: str, indexes: DatasetIndexes
) -> BusinessRelationshipSummary | None:
    """Summarize the user's prior relationship with a business."""

    if not business_id:
        return None

    history = indexes.business_history_by_user_business.get((user_id, business_id))
    if not history:
        return None

    opened = _to_int(history.get("messages_opened_30d"))
    dismissed = _to_int(history.get("messages_dismissed_30d"))
    replied = _to_int(history.get("messages_replied_30d"))
    activity = _to_int(history.get("activity_count_180d"))
    opted_out = bool(str(history.get("promotions_opted_out_at", "")))
    allows_promotions = _optional_bool(history.get("allows_promotions"))
    score = _safe_div(opened + (2 * replied) + activity, max(opened + dismissed + activity, 1))

    return BusinessRelationshipSummary(
        user_id=user_id,
        business_id=business_id,
        known_reason=str(history.get("why_user_knows_account", "")),
        last_activity_at=str(history.get("last_activity_at", "")),
        allows_promotions=allows_promotions,
        opted_out=opted_out,
        activity_count_180d=activity,
        messages_opened_30d=opened,
        messages_dismissed_30d=dismissed,
        messages_replied_30d=replied,
        relationship_strength=_relationship_strength(score, activity, opted_out),
        engagement_score=round(score, 3),
    )


def summarize_sender_familiarity(
    user_id: str, sender_user_id: str, indexes: DatasetIndexes
) -> SenderFamiliaritySummary | None:
    """Summarize previous user interaction with a personal sender."""

    if not sender_user_id:
        return None

    user_history = indexes.historical_messages_by_user.get(user_id, [])
    sender_history = [
        row for row in user_history if str(row.get("sender_user_id", "")) == sender_user_id
    ]
    opened = replied = dismissed = reported = 0
    for message in sender_history:
        event = indexes.events_by_message_id.get(str(message.get("message_id", "")), {})
        opened += _to_int(event.get("message_opened"))
        replied += _to_int(event.get("message_replied"))
        dismissed += _to_int(event.get("notification_dismissed"))
        reported += _to_int(event.get("message_reported"))

    score = _safe_div(opened + (2 * replied), max(len(sender_history) + dismissed + reported, 1))
    return SenderFamiliaritySummary(
        user_id=user_id,
        sender_user_id=sender_user_id,
        historical_message_count=len(sender_history),
        opened_count=opened,
        replied_count=replied,
        dismissed_count=dismissed,
        reported_count=reported,
        familiarity_level=_familiarity_level(len(sender_history), score, reported),
        engagement_score=round(score, 3),
    )


def is_in_quiet_hours(created_at: str, quiet_hours: str) -> bool:
    """Return whether a message timestamp falls inside the user's quiet hours."""

    if not created_at or not quiet_hours or "-" not in quiet_hours:
        return False

    timestamp = _parse_datetime(created_at)
    if timestamp is None:
        return False

    start_text, end_text = quiet_hours.split("-", 1)
    start = _parse_time(start_text)
    end = _parse_time(end_text)
    if start is None or end is None:
        return False

    current = timestamp.time()
    if start <= end:
        return start <= current < end
    return current >= start or current < end


def _notification_tolerance(dismissal_rate: float, report_rate: float) -> str:
    """Convert behavior rates into a coarse notification tolerance label."""

    if report_rate >= 0.08 or dismissal_rate >= 0.45:
        return "low"
    if dismissal_rate >= 0.25:
        return "medium"
    return "high"


def _engagement_level(score: float, dismissed: int) -> str:
    """Convert a group engagement score into a label."""

    if dismissed >= 8 and score < 0.7:
        return "low"
    if score >= 1.2:
        return "high"
    if score >= 0.6:
        return "medium"
    return "low"


def _relationship_strength(score: float, activity: int, opted_out: bool) -> str:
    """Convert business engagement into a relationship label."""

    if opted_out:
        return "opted_out"
    if activity >= 5 and score >= 0.8:
        return "strong"
    if activity > 0 or score >= 0.4:
        return "weak"
    return "none"


def _familiarity_level(message_count: int, score: float, reported: int) -> str:
    """Convert sender history into a familiarity label."""

    if reported > 0:
        return "risky"
    if message_count >= 3 and score >= 0.7:
        return "familiar"
    if message_count > 0:
        return "seen_before"
    return "new"


def _to_int(value: object) -> int:
    """Convert a CSV scalar to int, treating blanks as zero."""

    text = str(value or "").strip()
    if not text:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def _to_bool(value: object) -> bool:
    """Convert common CSV boolean encodings to bool."""

    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _optional_bool(value: object) -> bool | None:
    """Convert a CSV boolean value while preserving blanks as unknown."""

    text = str(value or "").strip()
    if text == "":
        return None
    return _to_bool(text)


def _safe_div(numerator: int | float, denominator: int | float) -> float:
    """Divide safely and round for stable downstream features."""

    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 3)


def _parse_datetime(value: str) -> datetime | None:
    """Parse dataset timestamps, returning None when malformed."""

    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M")
    except ValueError:
        return None


def _parse_time(value: str) -> time | None:
    """Parse quiet-hour time strings."""

    try:
        return datetime.strptime(value.strip(), "%H:%M").time()
    except ValueError:
        return None
