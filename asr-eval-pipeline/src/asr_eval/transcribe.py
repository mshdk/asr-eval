from pathlib import Path
from time import perf_counter
from typing import Any


_MODEL_CACHE: dict[str, Any] = {}


def _get_model(model_name: str) -> Any:
    if model_name not in _MODEL_CACHE:
        try:
            import whisper
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai-whisper' package is not installed. "
                "Install requirements with: pip install -r requirements.txt"
            ) from exc

        _MODEL_CACHE[model_name] = whisper.load_model(model_name)

    return _MODEL_CACHE[model_name]


def transcribe_audio(
    audio_path: str,
    model_name: str = "base",
    language: str | None = None,
) -> dict[str, Any]:
    """Transcribe an audio file with Whisper and return timing metadata."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {path}. Check the manifest audio_path value."
        )
    if not path.is_file():
        raise ValueError(f"Audio path is not a file: {path}")

    model = _get_model(model_name)
    transcribe_options: dict[str, Any] = {
        "task": "transcribe",
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "fp16": False,
    }
    if language:
        transcribe_options["language"] = language

    started = perf_counter()
    result = model.transcribe(str(path), **transcribe_options)
    latency_seconds = perf_counter() - started

    return {
        "transcript": result.get("text", "").strip(),
        "model": model_name,
        "language": language,
        "latency_seconds": latency_seconds,
        "audio_path": str(path),
    }
