"""CLI entrypoint for validating generated ``output.csv``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DEFAULT_DATASET_DIR, DEFAULT_OUTPUT_PATH
from evaluation.validators import validate_output


LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Validate the generated submission CSV."""

    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    dataset_dir = Path(args.dataset_dir).resolve()
    output_path = Path(args.output_path).resolve()
    report = validate_output(
        output_path=output_path,
        messages_path=dataset_dir / "messages.csv",
        history_path=dataset_dir / "message_history.csv",
    )

    if not report.issues:
        LOGGER.info("Output validation passed: %s", output_path)
        return

    for issue in report.issues:
        log = LOGGER.error if issue.severity == "error" else LOGGER.warning
        location = f" table={issue.table}" if issue.table else ""
        row = f" row={issue.row_id}" if issue.row_id else ""
        log("%s%s%s: %s", issue.code, location, row, issue.message)

    if report.has_errors:
        raise SystemExit("Output validation failed.")


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Validate generated output.csv.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH))
    return parser.parse_args()


if __name__ == "__main__":
    main()
