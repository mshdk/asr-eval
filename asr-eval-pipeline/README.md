# asr-eval-pipeline

A small ASR evaluation project for Danish and English audio.

It uses Whisper locally, calculates WER, writes simple result files, and exposes a small FastAPI API for transcription and evaluation. It is a working MVP that is easy to run, inspect, and extend.

## What It Does

- Transcribes audio with OpenAI Whisper (with the whisper model running locally).
- Supports Danish and English language hints.
- Normalizes text before calculating WER.
- Evaluates audio listed in a CSV manifest.
- Measures transcription latency.
- Writes per-sample results to CSV.
- Writes a small JSON summary.
- Provides FastAPI endpoints for transcription and evaluation.
- Runs in Docker with `ffmpeg` installed.

## What It Does Not Do

- It does not fine-tune any models.
- It does not support streaming inference.
- It has only a tiny example manifest.
- It does not include public ASR datasets.
- WER results depend a lot on the normalization rules.

## Setup

Use Python 3.11 or newer. The current dependency pin also works with Homebrew Python 3.14.

Whisper needs `ffmpeg` installed on the system.


Install the Python dependencies:

```bash
cd asr-eval-pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
pytest
```

The tests cover normalization, WER, and transcription options. They do not need real audio files.

## Run The API

From the project root:

```bash
PYTHONPATH=src uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Transcribe a Danish audio file:

```bash
curl -X POST "http://localhost:8000/transcribe?model=small&language=da" \
  -F "file=@data/samples/da_test.m4a"
```

Evaluate a Danish audio file against a reference:

```bash
curl -X POST "http://localhost:8000/evaluate?model=small&language=da" \
  -F "file=@data/samples/da_test.m4a" \
  -F "reference=det er en test"
```

Use `language=da` for Danish and `language=en` for English. If you leave `language` out, Whisper will try to detect the language itself.

The `base` model is fast, but its not great in danish, especially with short files. `small` is a better first choice for Danish testing if your machine can handle it.

## Run Batch Evaluation

Add audio files to `data/samples/`, then point to them from a manifest.

```bash
PYTHONPATH=src python scripts/run_eval.py \
  --manifest data/manifests/sample_manifest.csv \
  --model small \
  --output data/results/results.csv
```

The included sample manifest uses placeholder paths. If the audio files are missing, the script records a clear error for each missing sample instead of crashing the whole run.

## Manifest Format

The manifest is a CSV file with these columns:

```csv
id,language,audio_path,reference
da_001,da,data/samples/da_001.m4a,det er en test
en_001,en,data/samples/en_001.wav,this is a test
```

Column meanings:

- `id`: a stable sample id
- `language`: `da` or `en`
- `audio_path`: path to the audio file, usually relative to the project root
- `reference`: the expected transcript

WER needs a reference transcript. If you only want a transcription, use the `/transcribe` endpoint instead of the evaluation flow.

## Output Files

Batch evaluation writes:

- `data/results/results.csv`
- `data/results/summary.json`

The CSV contains one row per sample with the reference, prediction, normalized text, WER, latency, model name, and any error message.

The JSON summary contains the model name, sample count, average WER, average latency, WER by language, and sample count by language.

## Reading A Result

Example result:

```text
audio_path: data/samples/da_test.m4a
id: da_test
language: da
latency_seconds: 1.05
model: small
reference: det er en test
prediction: Det er en test.
normalized_reference: det er en test
normalized_prediction: det er en test
wer: 0.0
```

Here Whisper produced `Det er en test.`. After normalization, casing and punctuation were removed, so the prediction matched the reference exactly. That gives a WER of `0.0`, meaning no word errors for this sample.

The latency was about one second for a roughly 4 second file. That is around four times faster than playback with the Whisper `small` model (On my old M1 Mac mini). 

## Docker

Build and run the API:

```bash
docker compose up --build
```

Then open:

```text
http://localhost:8000
```

The Docker image uses `python:3.11-slim`, installs `ffmpeg`, installs Python requirements, sets `PYTHONPATH=/app/src`, and runs Uvicorn on port 8000.

## Notes

The first request for a model can be slow because Whisper has to load the model. If the model is not already downloaded, it may also need to fetch it first.

Very short clips can produce strange Whisper output, especially with smaller models. 

