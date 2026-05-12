from pathlib import Path
from typing import Any

from jiwer import wer

from asr_eval.manifest import load_manifest
from asr_eval.normalize import normalize_text
from asr_eval.transcribe import transcribe_audio


def calculate_wer(reference: str, prediction: str) -> float:
    normalized_reference = normalize_text(reference)
    normalized_prediction = normalize_text(prediction)

    if not normalized_reference and not normalized_prediction:
        return 0.0
    if not normalized_reference:
        return 1.0

    return float(wer(normalized_reference, normalized_prediction))


def evaluate_sample(sample: dict[str, Any], model_name: str = "base") -> dict[str, Any]:
    sample_id = sample.get("id", "")
    audio_path = sample.get("audio_path", "")
    reference = sample.get("reference", "")
    language = sample.get("language", "")

    if not audio_path:
        raise ValueError(f"Sample {sample_id or '<unknown>'} is missing audio_path.")
    if not reference:
        raise ValueError(f"Sample {sample_id or '<unknown>'} is missing reference text.")

    transcription = transcribe_audio(
        audio_path,
        model_name=model_name,
        language=language or None,
    )
    prediction = transcription["transcript"]
    normalized_reference = normalize_text(reference)
    normalized_prediction = normalize_text(prediction)

    return {
        "id": sample_id,
        "language": language,
        "audio_path": str(Path(audio_path)),
        "model": transcription["model"],
        "reference": reference,
        "prediction": prediction,
        "normalized_reference": normalized_reference,
        "normalized_prediction": normalized_prediction,
        "wer": calculate_wer(reference, prediction),
        "latency_seconds": transcription["latency_seconds"],
    }


def evaluate_manifest(manifest_path: str, model_name: str = "base") -> list[dict[str, Any]]:
    samples = load_manifest(manifest_path)
    results: list[dict[str, Any]] = []

    for sample in samples:
        try:
            results.append(evaluate_sample(sample, model_name=model_name))
        except (FileNotFoundError, ValueError) as exc:
            results.append(
                {
                    "id": sample.get("id", ""),
                    "language": sample.get("language", ""),
                    "audio_path": sample.get("audio_path", ""),
                    "model": model_name,
                    "reference": sample.get("reference", ""),
                    "prediction": "",
                    "normalized_reference": normalize_text(sample.get("reference", "")),
                    "normalized_prediction": "",
                    "wer": None,
                    "latency_seconds": None,
                    "error": str(exc),
                }
            )

    return results
