"""Build lookup dictionaries for efficient dataset access."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd

from schemas import DatasetBundle, DatasetIndexes, Row


def build_indexes(bundle: DatasetBundle) -> DatasetIndexes:
    """Build reusable lookup dictionaries from loaded dataset tables.

    Args:
        bundle: Loaded dataset tables.

    Returns:
        A :class:`DatasetIndexes` object used by later context, media, and
        routing modules.
    """

    users = _records(bundle.frame("users"))
    groups = _records(bundle.frame("groups"))
    businesses = _records(bundle.frame("business_accounts"))
    images = _records(bundle.frame("images"))
    voice_notes = _records(bundle.frame("voice_notes"))
    messages = _records(bundle.frame("messages"))
    history = _records(bundle.frame("message_history"))
    events = _records(bundle.frame("message_events"))
    group_members = _records(bundle.frame("group_members"))
    business_history = _records(bundle.frame("user_business_history"))
    daily_summaries = _records(bundle.frame("daily_notification_summary"))

    return DatasetIndexes(
        users_by_id=_by_key(users, "user_id"),
        groups_by_id=_by_key(groups, "group_id"),
        businesses_by_id=_by_key(businesses, "business_id"),
        images_by_id=_by_key(images, "image_id"),
        voice_notes_by_id=_by_key(voice_notes, "voice_note_id"),
        incoming_messages_by_id=_by_key(messages, "message_id"),
        historical_messages_by_id=_by_key(history, "message_id"),
        events_by_message_id=_by_key(events, "message_id"),
        group_member_by_group_user=_by_composite_key(
            group_members, ("group_id", "user_id")
        ),
        business_history_by_user_business=_by_composite_key(
            business_history, ("user_id", "business_id")
        ),
        daily_summaries_by_user=_group_by_key(daily_summaries, "user_id"),
        historical_messages_by_user=_group_by_key(history, "user_id"),
        historical_messages_by_group=_group_non_empty(history, "group_id"),
        historical_messages_by_business=_group_non_empty(history, "business_id"),
        historical_messages_by_sender=_group_non_empty(history, "sender_user_id"),
        events_by_user=_group_by_key(events, "user_id"),
    )


def _records(frame: pd.DataFrame) -> list[Row]:
    """Convert a DataFrame into row dictionaries."""

    return frame.to_dict(orient="records")


def _by_key(rows: Iterable[Row], key: str) -> dict[str, Row]:
    """Index rows by a single non-empty key.

    Validation is responsible for duplicate reporting. If duplicates exist, the
    last row wins here so downstream code still has a deterministic mapping.
    """

    return {str(row[key]): row for row in rows if str(row.get(key, ""))}


def _by_composite_key(
    rows: Iterable[Row], keys: tuple[str, ...]
) -> dict[tuple[str, ...], Row]:
    """Index rows by a composite key."""

    return {
        tuple(str(row[key]) for key in keys): row
        for row in rows
        if all(str(row.get(key, "")) for key in keys)
    }


def _group_by_key(rows: Iterable[Row], key: str) -> dict[str, list[Row]]:
    """Group rows by a key, including empty-key rows if present."""

    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key, ""))].append(row)
    return dict(grouped)


def _group_non_empty(rows: Iterable[Row], key: str) -> dict[str, list[Row]]:
    """Group rows by a key, skipping rows where the key is blank."""

    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        value = str(row.get(key, ""))
        if value:
            grouped[value].append(row)
    return dict(grouped)
