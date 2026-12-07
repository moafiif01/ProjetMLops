import json

from monitoring.drift_report import analyse, shap_from_audit_log
from src.config import AUDIT_LOG, COLUMNS
from src.data import load_site, split_cleveland
from src.explain import compute_shap


def test_no_alert_on_unseen_patients_from_same_hospital(bundle):
    _, X_test, _, _ = split_cleveland()
    summary, table = analyse(bundle.reference["shap"], compute_shap(bundle.explainer, X_test))
    assert summary["status"] == "OK"
    # Aucune variable ne doit dériver isolément sur des patients du même hôpital.
    assert table["psi"].max() < 0.5


def test_alert_on_patients_from_another_hospital(bundle):
    X, _ = load_site("hungarian")
    summary, table = analyse(bundle.reference["shap"], compute_shap(bundle.explainer, X))
    assert summary["status"] == "ALERTE"
    assert {"psi", "ks", "ks_p_bonferroni"} <= set(table.columns)


def test_float_noise_is_not_drift(bundle):
    reference = bundle.reference["shap"]
    _, table = analyse(reference, reference + 1e-7)
    assert table["psi"].max() < 0.05


def test_monitoring_uses_only_recent_predictions(bundle):
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"run_id": bundle.run_id, "shap": dict.fromkeys(COLUMNS, float(i))} for i in range(10)]
    lines.append({"run_id": "autre-version", "shap": dict.fromkeys(COLUMNS, 99.0)})
    AUDIT_LOG.write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    recent = shap_from_audit_log(bundle.run_id, last=3)
    assert recent["age"].tolist() == [7.0, 8.0, 9.0]
