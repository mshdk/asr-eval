from pathlib import Path

from asr_eval.transcribe import transcribe_audio


def test_transcribe_audio_uses_stable_decoding_options(monkeypatch, tmp_path) -> None:
    audio_path = tmp_path / "sample.m4a"
    audio_path.write_bytes(b"placeholder")
    calls = {}

    class FakeModel:
        def transcribe(self, path, **options):
            calls["path"] = path
            calls["options"] = options
            return {"text": " dette er en test "}

    monkeypatch.setattr("asr_eval.transcribe._get_model", lambda model_name: FakeModel())

    result = transcribe_audio(str(audio_path), model_name="base", language="da")

    assert calls["path"] == str(Path(audio_path))
    assert calls["options"] == {
        "task": "transcribe",
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "fp16": False,
        "language": "da",
    }
    assert result["transcript"] == "dette er en test"
    assert result["language"] == "da"
