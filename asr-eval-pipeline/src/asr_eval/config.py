from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_NAME = "base"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "sample_manifest.csv"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "data" / "results" / "results.csv"
