"""Contrôle de classement SHAP.

Compare le classement des variables du modèle candidat (dernier entraîné) à un classement de
référence versionné dans Git. Un modèle qui « raisonne » autrement est bloqué, même si
son AUC est bonne.

    python -m src.shap_gate            # contrôle (code retour 1 en cas d'échec)
    python -m src.shap_gate --update   # accepte le nouveau classement (à relire en PR)
"""

import argparse
import json
import sys

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from scipy.stats import spearmanr

from src.config import BASELINE_PATH, CANDIDATE, MODEL_NAME, TRACKING_URI
from src.explain import global_importance, load_reference

# Seuils calibrés par experiments/gate_calibration.py. Les 3 premières variables dominent
# nettement ; l'ordre des suivantes varie par simple hasard, d'où un Spearman tolérant.
MIN_SPEARMAN = 0.60
TOP_K = 3


def compare_rankings(importance: pd.Series, baseline: pd.Series) -> dict:
    """Corrélation de rang globale et recouvrement des variables dominantes."""
    rho = spearmanr(importance[baseline.index], baseline).statistic
    overlap = len(set(importance.nlargest(TOP_K).index) & set(baseline.nlargest(TOP_K).index))
    return {
        "spearman": float(rho),
        "top_overlap": overlap,
        "passed": bool(rho >= MIN_SPEARMAN and overlap == TOP_K),
    }


def load_baseline() -> pd.Series:
    return pd.Series(json.loads(BASELINE_PATH.read_text(encoding="utf-8")), dtype=float)


def candidate_importance() -> pd.Series:
    """Importance SHAP du modèle désigné par l'alias « candidate », et non du dernier run venu."""
    mlflow.set_tracking_uri(TRACKING_URI)
    try:
        run_id = MlflowClient().get_model_version_by_alias(MODEL_NAME, CANDIDATE).run_id
    except MlflowException:
        sys.exit("Aucun modèle candidat. Lancez d'abord : python -m src.train")
    return global_importance(load_reference(run_id)["shap"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="remplace le classement de référence")
    args = parser.parse_args()

    importance = candidate_importance()
    if args.update:
        BASELINE_PATH.write_text(json.dumps(importance.round(4).to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Référence mise à jour : {BASELINE_PATH}")
        return

    result = compare_rankings(importance, load_baseline())
    print(f"Spearman = {result['spearman']:.3f} (min {MIN_SPEARMAN})")
    print(f"Top-{TOP_K} communs = {result['top_overlap']} (attendu {TOP_K})")
    print("Contrôle SHAP : " + ("OK" if result["passed"] else "ÉCHEC"))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
