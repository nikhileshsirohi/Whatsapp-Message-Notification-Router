"""Shared data structures for loaded datasets and indexes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


Row = dict[str, Any]


@dataclass(frozen=True)
class DatasetBundle:
    """Container for all loaded dataset CSVs.

    DataFrames are stored by canonical dataset key, such as ``messages`` or
    ``business_accounts``. Values are loaded as strings with missing cells
    normalized to empty strings so downstream modules can treat blank IDs and
    text fields consistently.
    """

    dataset_dir: Path
    frames: dict[str, pd.DataFrame]

    def frame(self, name: str) -> pd.DataFrame:
        """Return a loaded DataFrame by canonical dataset key."""

        return self.frames[name]


@dataclass(frozen=True)
class DatasetIndexes:
    """Lookup dictionaries built from a :class:`DatasetBundle`."""

    users_by_id: dict[str, Row]
    groups_by_id: dict[str, Row]
    businesses_by_id: dict[str, Row]
    images_by_id: dict[str, Row]
    voice_notes_by_id: dict[str, Row]
    incoming_messages_by_id: dict[str, Row]
    historical_messages_by_id: dict[str, Row]
    events_by_message_id: dict[str, Row]
    group_member_by_group_user: dict[tuple[str, str], Row]
    business_history_by_user_business: dict[tuple[str, str], Row]
    daily_summaries_by_user: dict[str, list[Row]]
    historical_messages_by_user: dict[str, list[Row]]
    historical_messages_by_group: dict[str, list[Row]]
    historical_messages_by_business: dict[str, list[Row]]
    historical_messages_by_sender: dict[str, list[Row]]
    events_by_user: dict[str, list[Row]]


@dataclass(frozen=True)
class ValidationIssue:
    """A single dataset validation issue."""

    severity: str
    code: str
    message: str
    table: str | None = None
    row_id: str | None = None


@dataclass
class ValidationReport:
    """Validation issues collected while checking the dataset."""

    issues: list[ValidationIssue] = field(default_factory=list)

    def add(
        self,
        severity: str,
        code: str,
        message: str,
        table: str | None = None,
        row_id: str | None = None,
    ) -> None:
        """Append a validation issue to the report."""

        self.issues.append(
            ValidationIssue(
                severity=severity,
                code=code,
                message=message,
                table=table,
                row_id=row_id,
            )
        )

    @property
    def has_errors(self) -> bool:
        """Return whether any error-level issue was reported."""

        return any(issue.severity == "error" for issue in self.issues)

    @property
    def has_warnings(self) -> bool:
        """Return whether any warning-level issue was reported."""

        return any(issue.severity == "warning" for issue in self.issues)
