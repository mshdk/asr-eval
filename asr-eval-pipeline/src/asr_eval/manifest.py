import csv
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {"id", "language", "audio_path", "reference"}


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with path.open(newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        fieldnames = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fieldnames
        if missing:
            missing_list = ", ".join(sorted(missing))
            raise ValueError(f"Manifest {path} is missing required columns: {missing_list}")

        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError(f"Manifest {path} does not contain any samples.")

    return rows
