"""Entraîne une fois un modèle dans un registre MLflow temporaire, isolé du vrai."""

import os
import tempfile
from pathlib import Path

import pytest

# À définir avant tout import de src.config.
_TMP = Path(tempfile.mkdtemp(prefix="heart-risk-"))
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(_TMP / 'mlflow.db').as_posix()}"
os.environ["AUDIT_LOG"] = str(_TMP / "predictions.jsonl")
os.environ["AUDIT_KEY"] = "cle-de-test"


@pytest.fixture(scope="session")
def bundle():
    import mlflow

    from src.config import EXPERIMENT, TRACKING_URI
    from src.explain import load_bundle
    from src.train import train

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.create_experiment(EXPERIMENT, artifact_location=(_TMP / "artifacts").as_uri())
    train()
    return load_bundle()
