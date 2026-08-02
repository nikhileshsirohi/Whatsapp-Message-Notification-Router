"""Local validators for generated submission files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import REQUIRED_COLUMNS
from routing.classifier import ALLOWED_MESSAGE_TYPES
from schemas import ValidationReport


ALLOWED_ACTIONS = {"notify", "digest", "mute"}
OUTPUT_COLUMNS = REQUIRED_COLUMNS["output"]


def validate_output(
    output_path: str | Path,
    messages_path: str | Path,
    history_path: str | Path | None = None,
) -> ValidationReport:
    """Validate that ``output.csv`` satisfies the submission contract."""

    report = ValidationReport()
    output_file = Path(output_path)
    messages_file = Path(messages_path)
    history_file = Path(history_path) if history_path else None

    if not output_file.is_file():
        report.add("error", "missing_output", f"Output file missing: {output_file}")
        return report
    if not messages_file.is_file():
        report.add("error", "missing_messages", f"Messages file missing: {messages_file}")
        return report

    output = pd.read_csv(output_file, dtype=str, keep_default_na=False, na_filter=False)
    messages = pd.read_csv(messages_file, dtype=str, keep_default_na=False, na_filter=False)
    history_ids = _load_history_ids(history_file)

    _validate_columns(output, report)
    _validate_message_ids(output, messages, report)
    _validate_allowed_values(output, report)
    _validate_confidence(output, report)
    _validate_evidence(output, history_ids, report)
    return report


def _validate_columns(output: pd.DataFrame, report: ValidationReport) -> None:
    """Validate exact output column order."""

    if tuple(output.columns) != OUTPUT_COLUMNS:
        report.add(
            "error",
            "invalid_output_columns",
            "output.csv columns must match the required columns in exact order.",
            table="output",
        )


def _validate_message_ids(
    output: pd.DataFrame, messages: pd.DataFrame, report: ValidationReport
) -> None:
    """Validate row count, duplicates, and message ID coverage."""

    expected_ids = set(messages["message_id"])
    if "message_id" not in output.columns:
        report.add(
            "error",
            "missing_message_id_column",
            "output.csv must include message_id.",
            table="output",
        )
        return

    actual_ids = set(output["message_id"])
    if len(output) != len(messages):
        report.add(
            "error",
            "wrong_row_count",
            f"Expected {len(messages)} rows but found {len(output)}.",
            table="output",
        )
    duplicates = output.loc[output.duplicated("message_id", keep=False), "message_id"]
    if not duplicates.empty:
        report.add(
            "error",
            "duplicate_output_message_id",
            f"Duplicate output message_id(s): {', '.join(sorted(set(duplicates)))}",
            table="output",
        )
    missing = sorted(expected_ids - actual_ids)
    extra = sorted(actual_ids - expected_ids)
    if missing:
        report.add(
            "error",
            "missing_predictions",
            f"Missing prediction(s): {', '.join(missing[:10])}",
            table="output",
        )
    if extra:
        report.add(
            "error",
            "extra_predictions",
            f"Unknown prediction message_id(s): {', '.join(extra[:10])}",
            table="output",
        )


def _validate_allowed_values(output: pd.DataFrame, report: ValidationReport) -> None:
    """Validate allowed actions and message types."""

    for _, row in output.iterrows():
        message_id = str(row.get("message_id", ""))
        action = str(row.get("action", ""))
        message_type = str(row.get("message_type", ""))
        reason = str(row.get("reason", ""))
        if action not in ALLOWED_ACTIONS:
            report.add(
                "error",
                "invalid_action",
                f"Invalid action: {action}",
                table="output",
                row_id=message_id,
            )
        if message_type not in ALLOWED_MESSAGE_TYPES:
            report.add(
                "error",
                "invalid_message_type",
                f"Invalid message_type: {message_type}",
                table="output",
                row_id=message_id,
            )
        if not reason:
            report.add(
                "error",
                "missing_reason",
                "Reason must not be blank.",
                table="output",
                row_id=message_id,
            )


def _validate_confidence(output: pd.DataFrame, report: ValidationReport) -> None:
    """Validate confidence values are numeric and bounded."""

    for _, row in output.iterrows():
        message_id = str(row.get("message_id", ""))
        try:
            confidence = float(row.get("confidence", ""))
        except ValueError:
            report.add(
                "error",
                "invalid_confidence",
                "Confidence must be numeric.",
                table="output",
                row_id=message_id,
            )
            continue
        if not 0.0 <= confidence <= 1.0:
            report.add(
                "error",
                "confidence_out_of_range",
                "Confidence must be between 0 and 1.",
                table="output",
                row_id=message_id,
            )
        if confidence == 1.0:
            report.add(
                "warning",
                "overconfident_prediction",
                "Confidence should be calibrated below 1.0.",
                table="output",
                row_id=message_id,
            )


def _validate_evidence(
    output: pd.DataFrame, history_ids: set[str], report: ValidationReport
) -> None:
    """Validate evidence field formatting and historical IDs."""

    for _, row in output.iterrows():
        message_id = str(row.get("message_id", ""))
        evidence_text = str(row.get("evidence_message_ids", ""))
        if not evidence_text:
            report.add(
                "error",
                "missing_evidence_field",
                "evidence_message_ids must be 'none' or semicolon-separated IDs.",
                table="output",
                row_id=message_id,
            )
            continue
        if evidence_text == "none" or not history_ids:
            continue
        for evidence_id in evidence_text.split(";"):
            if evidence_id not in history_ids:
                report.add(
                    "warning",
                    "unknown_evidence_id",
                    f"Evidence ID is not in message_history.csv: {evidence_id}",
                    table="output",
                    row_id=message_id,
                )


def _load_history_ids(history_path: Path | None) -> set[str]:
    """Load historical message IDs for evidence validation."""

    if not history_path or not history_path.is_file():
        return set()
    history = pd.read_csv(history_path, dtype=str, keep_default_na=False, na_filter=False)
    if "message_id" not in history.columns:
        return set()
    return set(history["message_id"])
