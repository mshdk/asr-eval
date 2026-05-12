import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def _mean_or_none(values: list[float]) -> float | None:
    return float(mean(values)) if values else None


def _build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    valid_wer = [float(row["wer"]) for row in results if row.get("wer") is not None]
    valid_latency = [
        float(row["latency_seconds"])
        for row in results
        if row.get("latency_seconds") is not None
    ]

    wer_by_language: dict[str, list[float]] = defaultdict(list)
    sample_count_by_language: dict[str, int] = defaultdict(int)

    for row in results:
        language = row.get("language") or "unknown"
        sample_count_by_language[language] += 1
        if row.get("wer") is not None:
            wer_by_language[language].append(float(row["wer"]))

    return {
        "model": results[0].get("model") if results else None,
        "sample_count": len(results),
        "average_wer": _mean_or_none(valid_wer),
        "average_latency_seconds": _mean_or_none(valid_latency),
        "wer_by_language": {
            language: _mean_or_none(values)
            for language, values in sorted(wer_by_language.items())
        },
        "sample_count_by_language": dict(sorted(sample_count_by_language.items())),
    }


def write_results(results: list[dict[str, Any]], output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = sorted({key for row in results for key in row.keys()})
    with output.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    summary_path = output.with_name("summary.json")
    summary_path.write_text(
        json.dumps(_build_summary(results), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
