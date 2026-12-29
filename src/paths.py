"""Repository-relative default locations (override with environment variables).

CREST_DATA      preprocessed datasets produced by scripts/prepare_datasets.py (default: <repo>/data)
CREST_RESULTS   JSON outputs of bench/*.py                               (default: <repo>/results)
CREST_MODELS    local HuggingFace LLM checkpoints for bench/e2            (default: <repo>/models)
CREST_BUILD     JIT build directory for CUDA / OpenMP extensions          (default: <repo>/build)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("CREST_DATA", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("CREST_RESULTS", REPO_ROOT / "results"))
MODELS_DIR = Path(os.environ.get("CREST_MODELS", REPO_ROOT / "models"))
BUILD_DIR = Path(os.environ.get("CREST_BUILD", REPO_ROOT / "build"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
