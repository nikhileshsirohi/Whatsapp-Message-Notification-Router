"""End-to-end Message Notification Router entrypoint."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, TypeVar

from config import DEFAULT_CACHE_DIR, DEFAULT_DATASET_DIR, DEFAULT_OUTPUT_PATH
from context.enricher import enrich_message
from context.retrieval import HistoricalEvidence, retrieve_evidence
from data.indexes import build_indexes
from data.loader import load_dataset
from data.validation import validate_dataset
from llm.parser import ImageAnalysis, VoiceAnalysis
from media.image_processor import analyze_image
from media.voice_processor import analyze_voice_note
from output.writer import Prediction, write_output
from routing.classifier import classify_message
from routing.confidence import calculate_confidence
from routing.policy import route_message
from routing.reasons import generate_reason
from routing.safety import assess_safety
from schemas import DatasetBundle, DatasetIndexes, Row

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


T = TypeVar("T")
LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Run the complete deterministic router and write ``dataset/output.csv``."""

    args = _parse_args()
    _configure_logging(args.log_file)
    dataset_dir = Path(args.dataset_dir).resolve()
    output_path = Path(args.output_path).resolve()

    LOGGER.info("Loading dataset from %s", dataset_dir)
    bundle = load_dataset(dataset_dir)
    indexes = build_indexes(bundle)
    report = validate_dataset(bundle, indexes)
    _log_validation_report(report)
    if report.has_errors and not args.allow_invalid_dataset:
        raise SystemExit("Dataset validation failed. Use logs above to fix inputs.")

    messages = bundle.frame("messages").to_dict(orient="records")
    predictions: list[Prediction] = []
    LOGGER.info("Routing %d messages", len(messages))
    for message_row in _progress(messages, "Routing messages"):
        predictions.append(_route_one_message(message_row, bundle, indexes))

    write_output(predictions, output_path)
    LOGGER.info("Wrote %d predictions to %s", len(predictions), output_path)


def _route_one_message(
    message_row: Row,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
) -> Prediction:
    """Route one raw message row through the deterministic pipeline."""

    augmented_row = _augment_message_with_media(message_row, bundle, indexes)
    enriched = enrich_message(augmented_row, bundle, indexes)
    evidence = _select_decision_evidence(retrieve_evidence(enriched, indexes, limit=3))
    safety = assess_safety(enriched, evidence)
    classification = classify_message(enriched, safety, evidence)
    decision = route_message(enriched, classification, safety, evidence)
    confidence = calculate_confidence(enriched, decision, classification, safety, evidence)
    reason = generate_reason(enriched, decision, classification, safety, evidence)
    evidence_ids = ";".join(item.message_id for item in evidence) if evidence else "none"

    return Prediction(
        message_id=enriched.message_id,
        action=decision.action,
        message_type=classification.message_type,
        reason=reason,
        confidence=confidence,
        evidence_message_ids=evidence_ids,
    )


def _select_decision_evidence(
    evidence: tuple[HistoricalEvidence, ...]
) -> tuple[HistoricalEvidence, ...]:
    """Keep only historical evidence strong enough to support this decision."""

    return tuple(item for item in evidence if getattr(item, "score", 0.0) >= 6.0)


def _augment_message_with_media(
    message_row: Row,
    bundle: DatasetBundle,
    indexes: DatasetIndexes,
) -> Row:
    """Append cached media analysis text to a message row when available."""

    media_type = str(message_row.get("media_type", "") or "")
    media_id = str(message_row.get("media_id", "") or "")
    if not media_type or not media_id:
        return dict(message_row)

    row = dict(message_row)
    try:
        if media_type == "image":
            analysis = analyze_image(media_id, bundle, indexes, row.get("message_text", ""))
            _log_media_fallback(media_type, media_id, analysis.status, analysis.error)
            row["message_text"] = _append_image_analysis(str(row.get("message_text", "")), analysis)
        elif media_type == "voice":
            analysis = analyze_voice_note(media_id, bundle, indexes)
            _log_media_fallback(media_type, media_id, analysis.status, analysis.error)
            row["message_text"] = _append_voice_analysis(str(row.get("message_text", "")), analysis)
    except Exception:
        LOGGER.exception("Media analysis failed for %s %s", media_type, media_id)
    return row


def _log_media_fallback(media_type: str, media_id: str, status: str, error: str) -> None:
    """Log media fallbacks so missing OCR/transcripts are visible."""

    if status == "fallback":
        LOGGER.warning("%s media analysis fallback for %s: %s", media_type, media_id, error)


def _append_image_analysis(message_text: str, analysis: ImageAnalysis) -> str:
    """Combine original message text and structured image analysis text."""

    parts = [message_text.strip()]
    if analysis.ocr_text:
        parts.append(f"Image OCR: {analysis.ocr_text}")
    if analysis.summary:
        parts.append(f"Image summary: {analysis.summary}")
    if analysis.document_type != "unknown":
        parts.append(f"Image document type: {analysis.document_type}")
    if analysis.urgency != "unknown":
        parts.append(f"Image urgency: {analysis.urgency}")
    if analysis.payment_requests:
        parts.append(f"Image payment requests: {'; '.join(analysis.payment_requests)}")
    if analysis.scam_indicators:
        parts.append(f"Image scam indicators: {'; '.join(analysis.scam_indicators)}")
    if analysis.event_information:
        parts.append(f"Image event information: {'; '.join(analysis.event_information)}")
    if analysis.deadlines:
        parts.append(f"Image deadlines: {'; '.join(analysis.deadlines)}")
    return "\n".join(part for part in parts if part)


def _append_voice_analysis(message_text: str, analysis: VoiceAnalysis) -> str:
    """Combine original message text and structured voice analysis text."""

    parts = [message_text.strip()]
    if analysis.transcript:
        parts.append(f"Voice transcript: {analysis.transcript}")
    if analysis.summary:
        parts.append(f"Voice summary: {analysis.summary}")
    if analysis.urgency != "unknown":
        parts.append(f"Voice urgency: {analysis.urgency}")
    if analysis.action_items:
        parts.append(f"Voice action items: {'; '.join(analysis.action_items)}")
    if analysis.scam_indicators:
        parts.append(f"Voice scam indicators: {'; '.join(analysis.scam_indicators)}")
    if analysis.deadlines:
        parts.append(f"Voice deadlines: {'; '.join(analysis.deadlines)}")
    return "\n".join(part for part in parts if part)


def _progress(items: Iterable[T], description: str) -> Iterable[T]:
    """Wrap an iterable in tqdm when available."""

    if tqdm is None:
        return items
    return tqdm(items, desc=description)


def _configure_logging(log_file: str | Path | None) -> None:
    """Configure console and optional file logging."""

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        path = Path(log_file)
    else:
        path = DEFAULT_CACHE_DIR / "router.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    handlers.append(logging.FileHandler(path, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


def _log_validation_report(report: object) -> None:
    """Log dataset validation issues without taking a dependency on formatting."""

    issues = getattr(report, "issues", [])
    if not issues:
        LOGGER.info("Dataset validation passed")
        return
    for issue in issues:
        log = LOGGER.error if issue.severity == "error" else LOGGER.warning
        location = f" table={issue.table}" if issue.table else ""
        row = f" row={issue.row_id}" if issue.row_id else ""
        log("%s%s%s: %s", issue.code, location, row, issue.message)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Run the Message Notification Router.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--log-file", default=None)
    parser.add_argument(
        "--allow-invalid-dataset",
        action="store_true",
        help="Continue even if dataset validation reports errors.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
