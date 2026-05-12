import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, Query, UploadFile

from asr_eval.evaluate import calculate_wer
from asr_eval.normalize import normalize_text
from asr_eval.transcribe import transcribe_audio


app = FastAPI(title="ASR Eval Pipeline", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _save_upload_to_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.file.read())
        return Path(tmp.name)


@app.post("/transcribe")
def transcribe_endpoint(
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Query()] = "base",
    language: Annotated[str | None, Query()] = None,
) -> dict[str, float | str]:
    temp_path = _save_upload_to_temp(file)
    try:
        result = transcribe_audio(str(temp_path), model_name=model, language=language)
        return {
            "model": result["model"],
            "language": result["language"] or "",
            "transcript": result["transcript"],
            "latency_seconds": result["latency_seconds"],
        }
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/evaluate")
def evaluate_endpoint(
    file: Annotated[UploadFile, File()],
    reference: Annotated[str, Form()],
    model: Annotated[str, Query()] = "base",
    language: Annotated[str | None, Query()] = None,
) -> dict[str, float | str]:
    temp_path = _save_upload_to_temp(file)
    try:
        transcription = transcribe_audio(
            str(temp_path),
            model_name=model,
            language=language,
        )
        prediction = transcription["transcript"]
        normalized_reference = normalize_text(reference)
        normalized_prediction = normalize_text(prediction)

        return {
            "model": transcription["model"],
            "language": transcription["language"] or "",
            "reference": reference,
            "prediction": prediction,
            "normalized_reference": normalized_reference,
            "normalized_prediction": normalized_prediction,
            "wer": calculate_wer(reference, prediction),
            "latency_seconds": transcription["latency_seconds"],
        }
    finally:
        temp_path.unlink(missing_ok=True)
