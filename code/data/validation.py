"""Dataset validation helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import (
    ALLOWED_MEDIA_TYPES,
    CSV_KEY_BY_FILE,
    PRIMARY_KEYS,
    REQUIRED_COLUMNS,
    REQUIRED_CSV_FILES,
)
from schemas import DatasetBundle, DatasetIndexes, ValidationReport


def validate_dataset(bundle: DatasetBundle, indexes: DatasetIndexes) -> ValidationReport:
    """Validate loaded dataset tables and cross-file references.

    Args:
        bundle: Loaded dataset tables.
        indexes: Lookup dictionaries built from the bundle.

    Returns:
        A report containing errors and warnings. Errors indicate data that would
        make the pipeline unreliable; warnings indicate suspicious but possibly
        survivable issues.
    """

    report = ValidationReport()
    _validate_required_files(bundle.dataset_dir, report)
    _validate_required_columns(bundle, report)
    _validate_duplicate_primary_keys(bundle, report)
    _validate_message_references(bundle, indexes, report)
    _validate_media_catalog(bundle, report)
    return report


def _validate_required_files(dataset_dir: Path, report: ValidationReport) -> None:
    """Report any missing required CSV file."""

    for filename in REQUIRED_CSV_FILES:
        if not (dataset_dir / filename).is_file():
            report.add(
                "error",
                "missing_csv",
                f"Required CSV is missing: {filename}",
                table=CSV_KEY_BY_FILE[filename],
            )


def _validate_required_columns(
    bundle: DatasetBundle, report: ValidationReport
) -> None:
    """Report missing or out-of-order required columns."""

    for table_name, required_columns in REQUIRED_COLUMNS.items():
        frame = bundle.frame(table_name)
        actual_columns = tuple(frame.columns)
        missing = [column for column in required_columns if column not in frame.columns]
        if missing:
            report.add(
                "error",
                "missing_columns",
                f"Missing required column(s): {', '.join(missing)}",
                table=table_name,
            )

        if table_name == "output" and actual_columns != required_columns:
            report.add(
                "error",
                "invalid_output_columns",
                "output.csv columns must match the required order exactly.",
                table=table_name,
            )


def _validate_duplicate_primary_keys(
    bundle: DatasetBundle, report: ValidationReport
) -> None:
    """Report duplicate primary IDs or composite keys."""

    for table_name, primary_key in PRIMARY_KEYS.items():
        frame = bundle.frame(table_name)
        if any(column not in frame.columns for column in primary_key):
            continue

        duplicate_mask = frame.duplicated(list(primary_key), keep=False)
        if not duplicate_mask.any():
            continue

        duplicates = _format_duplicate_keys(frame.loc[duplicate_mask], primary_key)
        report.add(
            "error",
            "duplicate_primary_key",
            f"Duplicate primary key value(s): {duplicates}",
            table=table_name,
        )


def _validate_message_references(
    bundle: DatasetBundle, indexes: DatasetIndexes, report: ValidationReport
) -> None:
    """Validate user, group, business, and media references in message tables."""

    for table_name in ("messages", "message_history", "sample_messages"):
        frame = bundle.frame(table_name)
        for _, row in frame.iterrows():
            row_id = str(row.get("message_id", ""))
            user_id = str(row.get("user_id", ""))
            group_id = str(row.get("group_id", ""))
            business_id = str(row.get("business_id", ""))
            media_type = str(row.get("media_type", ""))
            media_id = str(row.get("media_id", ""))

            if user_id and user_id not in indexes.users_by_id:
                report.add(
                    "error",
                    "missing_user_reference",
                    f"Message references unknown user_id: {user_id}",
                    table=table_name,
                    row_id=row_id,
                )

            if group_id and group_id not in indexes.groups_by_id:
                report.add(
                    "error",
                    "missing_group_reference",
                    f"Message references unknown group_id: {group_id}",
                    table=table_name,
                    row_id=row_id,
                )

            if business_id and business_id not in indexes.businesses_by_id:
                report.add(
                    "error",
                    "missing_business_reference",
                    f"Message references unknown business_id: {business_id}",
                    table=table_name,
                    row_id=row_id,
                )

            if media_type not in ALLOWED_MEDIA_TYPES:
                report.add(
                    "error",
                    "invalid_media_type",
                    f"Message has invalid media_type: {media_type}",
                    table=table_name,
                    row_id=row_id,
                )
                continue

            _validate_media_reference(
                table_name=table_name,
                row_id=row_id,
                media_type=media_type,
                media_id=media_id,
                bundle=bundle,
                indexes=indexes,
                report=report,
            )


def _validate_media_reference(
    table_name: str,
    row_id: str,
    media_type: str,
    media_id: str,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
    report: ValidationReport,
) -> None:
    """Validate a single image or voice-note reference."""

    if not media_type and not media_id:
        return

    if media_type and not media_id:
        report.add(
            "error",
            "missing_media_id",
            f"Message has media_type={media_type} but no media_id.",
            table=table_name,
            row_id=row_id,
        )
        return

    if media_id and not media_type:
        report.add(
            "warning",
            "media_id_without_type",
            f"Message has media_id={media_id} but blank media_type.",
            table=table_name,
            row_id=row_id,
        )
        return

    media_catalog = (
        indexes.images_by_id if media_type == "image" else indexes.voice_notes_by_id
    )
    if media_id not in media_catalog:
        report.add(
            "error",
            "missing_media_reference",
            f"Message references unknown {media_type} media_id: {media_id}",
            table=table_name,
            row_id=row_id,
        )
        return

    file_path = str(media_catalog[media_id].get("file_path", ""))
    if not file_path:
        report.add(
            "error",
            "missing_media_file_path",
            f"Media catalog row has no file_path for media_id: {media_id}",
            table=table_name,
            row_id=row_id,
        )
        return

    resolved_path = bundle.dataset_dir / file_path
    if not resolved_path.is_file():
        report.add(
            "error",
            "missing_media_file",
            f"Media file does not exist: {file_path}",
            table=table_name,
            row_id=row_id,
        )


def _validate_media_catalog(
    bundle: DatasetBundle, report: ValidationReport
) -> None:
    """Validate that media catalog paths point to files."""

    media_tables = (
        ("images", "image_id"),
        ("voice_notes", "voice_note_id"),
    )
    for table_name, id_column in media_tables:
        frame = bundle.frame(table_name)
        for _, row in frame.iterrows():
            media_id = str(row.get(id_column, ""))
            file_path = str(row.get("file_path", ""))
            if not file_path:
                report.add(
                    "error",
                    "missing_media_file_path",
                    f"Media catalog row has no file_path for media_id: {media_id}",
                    table=table_name,
                    row_id=media_id,
                )
                continue

            if not (bundle.dataset_dir / file_path).is_file():
                report.add(
                    "error",
                    "missing_media_file",
                    f"Media file does not exist: {file_path}",
                    table=table_name,
                    row_id=media_id,
                )


def _format_duplicate_keys(frame: pd.DataFrame, primary_key: tuple[str, ...]) -> str:
    """Format duplicate key values for a compact validation message."""

    key_frame = frame.loc[:, list(primary_key)].drop_duplicates()
    values = [
        "|".join(str(value) for value in row)
        for row in key_frame.itertuples(index=False, name=None)
    ]
    preview = values[:10]
    suffix = "" if len(values) <= 10 else f" and {len(values) - 10} more"
    return ", ".join(preview) + suffix
