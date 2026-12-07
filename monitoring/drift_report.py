"""Rapport de dérive des explications SHAP (PSI, KS) et des performances.

    python -m monitoring.drift_report                     # 200 dernières prédictions de l'API
    python -m monitoring.drift_report --last 500          # fenêtre plus large
    python -m monitoring.drift_report --site hungarian    # données d'un autre hôpital

Produit un tableau JSON et un rapport HTML Evidently dans reports/.
Avec --fail-on-alert, le code retour est 1 en cas d'alerte (pour une tâche planifiée).
"""

import argparse
import json
import sys

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset

from monitoring.stats import drift_test, ks_table
from src.config import AUDIT_LOG, COLUMNS, DECISION_THRESHOLD, ROOT
from src.data import SITES, load_site, split_cleveland
from src.explain import Bundle, compute_shap, global_importance, load_bundle

WARNING_P, ALERT_P = 0.05, 0.01
MIN_BATCH = 30
# Fenêtre glissante : sur tout l'historique, une dérive récente serait diluée.
DEFAULT_WINDOW = 200


def analyse(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Verdict global (PSI pondéré par l'importance SHAP) et détail par variable."""
    # Arrondi commun : un écart de 1e-7 ne doit pas faire changer de classe une valeur discrète.
    reference, current = reference.round(4), current.round(4)
    result = drift_test(reference, current, weights=global_importance(reference))
    status = "ALERTE" if result.p_value < ALERT_P else "VIGILANCE" if result.p_value < WARNING_P else "OK"
    table = ks_table(reference, current).assign(
        psi=result.psi,
        importance_ref=reference.abs().mean(),
        importance_cur=current.abs().mean(),
    )
    summary = {
        "status": status,
        "weighted_psi": round(result.score, 4),
        "p_value": round(result.p_value, 4),
        "n_reference": len(reference),
        "n_current": len(current),
    }
    return summary, table.sort_values("psi", ascending=False).round(4)


def shap_from_audit_log(run_id: str, last: int) -> pd.DataFrame:
    """SHAP des `last` dernières prédictions servies par la version en production."""
    if not AUDIT_LOG.exists():
        sys.exit("Aucune prédiction journalisée. Utilisez --site, ou appelez d'abord /predict.")
    entries = [json.loads(line) for line in AUDIT_LOG.read_text(encoding="utf-8").splitlines()]
    recent = [e["shap"] for e in entries if e["run_id"] == run_id][-last:]
    return pd.DataFrame(recent, columns=COLUMNS)


def labelled(bundle: Bundle, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    proba = bundle.model.predict_proba(X)[:, 1]
    return pd.DataFrame({"target": y.to_numpy(), "prediction": (proba >= DECISION_THRESHOLD).astype(int)})


def evidently_html(path, preset, reference, current, definition=None) -> None:
    definition = definition or DataDefinition(numerical_columns=list(reference.columns))
    datasets = [Dataset.from_pandas(df.reset_index(drop=True), definition) for df in (current, reference)]
    Report([preset]).run(*datasets).save_html(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", choices=SITES, help="analyse les patients de cet hôpital")
    parser.add_argument("--last", type=int, default=DEFAULT_WINDOW, help="taille de la fenêtre de prédictions")
    parser.add_argument("--fail-on-alert", action="store_true")
    args = parser.parse_args()

    bundle = load_bundle()
    reference = bundle.reference["shap"]
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    if args.site:
        # Pour Cleveland, on prend les patients jamais vus à l'entraînement.
        _, X_test, _, y_test = split_cleveland()
        X, y = (X_test, y_test) if args.site == "cleveland" else load_site(args.site)
        current = compute_shap(bundle.explainer, X)
        evidently_html(
            out / f"performance_{args.site}.html",
            ClassificationPreset(),
            labelled(bundle, X_test, y_test),
            labelled(bundle, X, y),
            DataDefinition(
                classification=[BinaryClassification(target="target", prediction_labels="prediction")],
                categorical_columns=["target", "prediction"],
            ),
        )
    else:
        current = shap_from_audit_log(bundle.run_id, args.last)
    if len(current) < MIN_BATCH:
        sys.exit(f"Seulement {len(current)} prédictions : il en faut au moins {MIN_BATCH} pour conclure.")

    name = args.site or "production"
    summary, table = analyse(reference, current)
    evidently_html(out / f"drift_{name}.html", DataDriftPreset(), reference, current)
    report = {"source": name, "model_version": bundle.model_version, "run_id": bundle.run_id, **summary}
    report["features"] = table.to_dict(orient="index")
    (out / f"drift_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[{summary['status']}] {name} : PSI pondéré = {summary['weighted_psi']}, p = {summary['p_value']}")
    print(table.to_string())
    if args.fail_on_alert and summary["status"] == "ALERTE":
        sys.exit(1)


if __name__ == "__main__":
    main()
