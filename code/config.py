"""Shared configuration for the Message Notification Router."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
load_dotenv(PROJECT_ROOT / ".env")


DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT_PATH = DEFAULT_DATASET_DIR / "output.csv"
DEFAULT_CACHE_DIR = CODE_DIR / ".cache"
MEDIA_CACHE_DIR = DEFAULT_CACHE_DIR / "media"

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")
OPENAI_TEXT_MODEL = os.getenv("OPENAI_TEXT_MODEL", "gpt-4o-mini")
OPENAI_TRANSCRIPTION_MODEL = os.getenv(
    "OPENAI_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe"
)
OPENAI_REQUEST_TIMEOUT_SECONDS = float(os.getenv("OPENAI_REQUEST_TIMEOUT_SECONDS", "60"))
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "2"))

REQUIRED_CSV_FILES: tuple[str, ...] = (
    "messages.csv",
    "output.csv",
    "sample_messages.csv",
    "users.csv",
    "groups.csv",
    "group_members.csv",
    "business_accounts.csv",
    "user_business_history.csv",
    "message_history.csv",
    "message_events.csv",
    "images.csv",
    "voice_notes.csv",
    "daily_notification_summary.csv",
)

CSV_KEY_BY_FILE: dict[str, str] = {
    "messages.csv": "messages",
    "output.csv": "output",
    "sample_messages.csv": "sample_messages",
    "users.csv": "users",
    "groups.csv": "groups",
    "group_members.csv": "group_members",
    "business_accounts.csv": "business_accounts",
    "user_business_history.csv": "user_business_history",
    "message_history.csv": "message_history",
    "message_events.csv": "message_events",
    "images.csv": "images",
    "voice_notes.csv": "voice_notes",
    "daily_notification_summary.csv": "daily_notification_summary",
}

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "messages": (
        "message_id",
        "user_id",
        "conversation_type",
        "group_id",
        "business_id",
        "sender_user_id",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
        "forwarded_count",
    ),
    "output": (
        "message_id",
        "action",
        "message_type",
        "reason",
        "confidence",
        "evidence_message_ids",
    ),
    "sample_messages": (
        "message_id",
        "user_id",
        "conversation_type",
        "group_id",
        "business_id",
        "sender_user_id",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
        "forwarded_count",
        "action",
        "message_type",
        "reason",
        "confidence",
        "evidence_message_ids",
    ),
    "users": (
        "user_id",
        "do_not_disturb_window",
        "messages_opened_30d",
        "messages_replied_30d",
        "notifications_dismissed_30d",
        "messages_reported_30d",
    ),
    "groups": (
        "group_id",
        "group_name",
        "group_type",
        "member_count",
        "admin_count",
        "created_at",
        "messages_30d",
    ),
    "group_members": (
        "group_id",
        "user_id",
        "role",
        "joined_at",
        "messages_sent_30d",
        "messages_read_30d",
        "replies_sent_30d",
        "notifications_dismissed_30d",
        "group_muted_by_user",
    ),
    "business_accounts": (
        "business_id",
        "display_name",
        "brand_name",
        "category",
        "verified",
        "official_domain",
        "domain_used_by_sender",
        "account_age_days",
        "messages_sent_30d",
        "user_reports_30d",
        "domain_used_by_sender_age_days",
    ),
    "user_business_history": (
        "user_id",
        "business_id",
        "why_user_knows_account",
        "last_activity_at",
        "allows_promotions",
        "promotions_opted_out_at",
        "activity_count_180d",
        "messages_opened_30d",
        "messages_dismissed_30d",
        "messages_replied_30d",
        "last_reply_at",
    ),
    "message_history": (
        "message_id",
        "user_id",
        "conversation_type",
        "group_id",
        "business_id",
        "sender_user_id",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
        "forwarded_count",
    ),
    "message_events": (
        "user_id",
        "message_id",
        "message_opened",
        "message_replied",
        "reaction_time_minutes",
        "notification_dismissed",
        "muted_after_message",
        "message_reported",
    ),
    "images": ("image_id", "file_path"),
    "voice_notes": ("voice_note_id", "file_path"),
    "daily_notification_summary": (
        "user_id",
        "date",
        "notifications_sent",
        "notifications_dismissed",
    ),
}

PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "messages": ("message_id",),
    "output": ("message_id",),
    "sample_messages": ("message_id",),
    "users": ("user_id",),
    "groups": ("group_id",),
    "group_members": ("group_id", "user_id"),
    "business_accounts": ("business_id",),
    "user_business_history": ("user_id", "business_id"),
    "message_history": ("message_id",),
    "message_events": ("user_id", "message_id"),
    "images": ("image_id",),
    "voice_notes": ("voice_note_id",),
    "daily_notification_summary": ("user_id", "date"),
}

ALLOWED_MEDIA_TYPES = {"", "image", "voice"}
