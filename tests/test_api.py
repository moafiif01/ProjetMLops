import json

import pytest
from fastapi.testclient import TestClient

from src.config import AUDIT_LOG

PATIENT = {
    "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
    "thalach": 120, "exang": 1, "oldpeak": 2.3, "slope": 2, "ca": 2, "thal": 7,
}  # fmt: skip


@pytest.fixture
def client(bundle):
    from src.app import app

    with TestClient(app) as c:
        yield c


def test_predict_returns_probability_and_top3(client):
    body = client.post("/predict", json=PATIENT).json()
    assert 0 <= body["probability"] <= 1
    strengths = [abs(f["shap"]) for f in body["top_factors"]]
    assert len(strengths) == 3 and strengths == sorted(strengths, reverse=True)


def test_coded_values_are_explained(client):
    factors = client.post("/predict", json=PATIENT).json()["top_factors"]
    labels = {f["feature"]: f["value_label"] for f in factors}
    assert labels.get("cp", "asymptomatique") == "asymptomatique"
    assert labels.get("thal", "défaut réversible") == "défaut réversible"


def test_missing_exams_are_accepted_and_reported(client):
    response = client.post("/predict", json={**PATIENT, "slope": None, "thal": None})
    assert response.json()["missing_exams"] == ["slope", "thal"]


def test_no_real_patient_is_rejected():
    """Les bornes de validation ne doivent écarter aucun patient réel des quatre hôpitaux."""
    from src.app import Patient
    from src.data import SITES, load_site

    for site in SITES:
        X, _ = load_site(site)
        for record in X.to_dict("records"):
            Patient(**{k: None if v != v else v for k, v in record.items()})


def test_invalid_input_is_rejected(client):
    assert client.post("/predict", json={**PATIENT, "chol": 0}).status_code == 422


def test_audit_log_is_traceable_without_raw_clinical_data(client):
    request_id = client.post("/predict", json=PATIENT).json()["request_id"]
    entry = json.loads(AUDIT_LOG.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["request_id"] == request_id
    assert {"model_version", "explainer_version", "run_id", "input_hmac"} <= entry.keys()
    assert not set(PATIENT) & entry.keys()
