"""Write router predictions to the required submission CSV."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from config import REQUIRED_COLUMNS


OUTPUT_COLUMNS = REQUIRED_COLUMNS["output"]


@dataclass(frozen=True)
class Prediction:
    """One final prediction row for ``output.csv``."""

    message_id: str
    action: str
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: str

    def as_row(self) -> dict[str, str]:
        """Serialize prediction values to CSV-safe strings."""

        return {
            "message_id": self.message_id,
            "action": self.action,
            "message_type": self.message_type,
            "reason": self.reason,
            "confidence": f"{self.confidence:.3f}".rstrip("0").rstrip("."),
            "evidence_message_ids": self.evidence_message_ids or "none",
        }


def write_output(predictions: list[Prediction], output_path: str | Path) -> None:
    """Write predictions with the exact required columns and order."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(prediction.as_row())
