from asr_eval.evaluate import calculate_wer
from asr_eval.evaluate import evaluate_sample


def test_calculate_wer_exact_match_after_normalization() -> None:
    assert calculate_wer("Hello, world!", "hello world") == 0.0


def test_calculate_wer_one_substitution() -> None:
    assert calculate_wer("hello world", "hello there") == 0.5


def test_calculate_wer_empty_strings() -> None:
    assert calculate_wer("", "") == 0.0


def test_calculate_wer_empty_reference_with_prediction() -> None:
    assert calculate_wer("", "unexpected words") == 1.0


def test_calculate_wer_danish_normalized_match() -> None:
    assert calculate_wer("Jeg bor på Ærø.", "jeg bor på ærø") == 0.0


def test_evaluate_sample_passes_language_to_transcriber(monkeypatch) -> None:
    calls = {}

    def fake_transcribe_audio(audio_path, model_name="base", language=None):
        calls["audio_path"] = audio_path
        calls["model_name"] = model_name
        calls["language"] = language
        return {
            "transcript": "jeg tester dansk tale",
            "model": model_name,
            "language": language,
            "latency_seconds": 0.1,
            "audio_path": audio_path,
        }

    monkeypatch.setattr("asr_eval.evaluate.transcribe_audio", fake_transcribe_audio)

    result = evaluate_sample(
        {
            "id": "da_001",
            "language": "da",
            "audio_path": "data/samples/da_001.m4a",
            "reference": "Jeg tester dansk tale",
        },
        model_name="base",
    )

    assert calls["language"] == "da"
    assert result["wer"] == 0.0
