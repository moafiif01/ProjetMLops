"""API de prédiction : probabilité de maladie coronarienne + 3 principaux facteurs SHAP.

uvicorn src.app:app
"""

import hashlib
import hmac
import json
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.config import AUDIT_KEY_FILE, AUDIT_LOG, COLUMNS
from src.explain import compute_shap, load_bundle, top_factors

DISCLAIMER = "Projet pédagogique : ne remplace pas un avis médical."


class Patient(BaseModel):
    """Les bornes rejettent les erreurs de saisie. Un examen non réalisé vaut null."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
                "thalach": 120, "exang": 1, "oldpeak": 2.3, "slope": 2, "ca": 2, "thal": 7,
            }
        },
    )  # fmt: skip

    age: float = Field(ge=18, le=110)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=1, le=4)
    trestbps: float | None = Field(default=None, ge=60, le=260)
    chol: float | None = Field(default=None, ge=80, le=700)
    fbs: int | None = Field(default=None, ge=0, le=1)
    restecg: int | None = Field(default=None, ge=0, le=2)
    thalach: float | None = Field(default=None, ge=50, le=230)
    exang: int | None = Field(default=None, ge=0, le=1)
    oldpeak: float | None = Field(default=None, ge=-3, le=10)
    slope: int | None = Field(default=None, ge=1, le=3)
    ca: int | None = Field(default=None, ge=0, le=3)
    thal: int | None = Field(default=None, ge=3, le=7)


def audit_key() -> bytes:
    """Clé HMAC du journal : variable AUDIT_KEY, sinon clé aléatoire propre à l'installation.

    La clé n'est jamais dans le code : sans elle, impossible de recalculer les empreintes
    et donc de retrouver les données d'un patient par essais successifs.
    """
    if key := os.getenv("AUDIT_KEY"):
        return key.encode()
    if not AUDIT_KEY_FILE.exists():
        AUDIT_KEY_FILE.write_text(secrets.token_hex(32), encoding="utf-8")
    return AUDIT_KEY_FILE.read_text(encoding="utf-8").strip().encode()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load_bundle vérifie l'explainer : s'il est incohérent, l'API refuse de démarrer.
    app.state.bundle = load_bundle()
    app.state.audit_key = audit_key()
    yield


# Télémétrie coupée : aucune donnée de requête ne sort du service (et FastAPI 0.165 plante
# avec OpenTelemetry 1.46, que MLflow active).
app = FastAPI(
    title="Risque cardiaque explicable",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


def write_audit(request_id: str, app_state, patient: Patient, probability: float, shap_row: pd.Series) -> None:
    """Journal d'audit sans données cliniques brutes : empreinte des entrées + SHAP.

    L'empreinte permet de vérifier a posteriori qu'un dossier correspond à une décision.
    Les valeurs SHAP servent au monitoring de dérive.
    """
    bundle = app_state.bundle
    entry = {
        "request_id": request_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "model_version": bundle.model_version,
        "explainer_version": bundle.explainer_version,
        "run_id": bundle.run_id,
        "input_hmac": hmac.new(app_state.audit_key, patient.model_dump_json().encode(), hashlib.sha256).hexdigest(),
        "probability": probability,
        "shap": {f: float(v) for f, v in shap_row.items()},
    }
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


@app.get("/health")
def health(request: Request) -> dict:
    b = request.app.state.bundle
    return {"status": "ok", "model_version": b.model_version, "explainer_version": b.explainer_version}


@app.post("/predict")
def predict(patient: Patient, request: Request) -> dict:
    bundle = request.app.state.bundle
    X = pd.DataFrame([patient.model_dump()], columns=COLUMNS).astype(float)
    probability = round(float(bundle.model.predict_proba(X)[0, 1]), 4)
    shap_row = compute_shap(bundle.explainer, X).iloc[0]

    request_id = str(uuid.uuid4())
    write_audit(request_id, request.app.state, patient, probability, shap_row)
    return {
        "request_id": request_id,
        "probability": probability,
        "top_factors": top_factors(shap_row, X.iloc[0]),
        # Le modèle a peu vu de données manquantes : à signaler au clinicien.
        "missing_exams": [c for c in COLUMNS if X[c].isna().all()],
        "model_version": bundle.model_version,
        "explainer_version": bundle.explainer_version,
        "disclaimer": DISCLAIMER,
    }
