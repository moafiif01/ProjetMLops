"""Calcul, chargement et vérification des explications SHAP."""

from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from src.config import ALIAS, COLUMNS, EXPLAINER_NAME, FEATURES, MODEL_NAME, TRACKING_URI, VALUE_LABELS

SHAP_REFERENCE = "shap_reference.json"


class ExplainerMismatch(RuntimeError):
    """L'explainer chargé ne reproduit pas les explications enregistrées à l'entraînement."""


@dataclass
class Bundle:
    """Modèle et explainer issus du même run d'entraînement."""

    model: object
    explainer: object
    reference: dict  # {"inputs": DataFrame, "shap": DataFrame}
    run_id: str
    model_version: str
    explainer_version: str


def compute_shap(explainer, X: pd.DataFrame) -> pd.DataFrame:
    """Valeurs SHAP en log-odds : positif = augmente le risque prédit.

    Converties en float64 : SHAP renvoie du float32, et un float32 arrondi (0.0095 devient
    0.0094999...) tomberait dans une autre classe que la même valeur relue depuis MLflow.
    """
    values = explainer.shap_values(X[COLUMNS]).astype("float64")
    return pd.DataFrame(values, columns=COLUMNS, index=X.index)


def global_importance(shap_values: pd.DataFrame) -> pd.Series:
    """Importance globale : moyenne de |SHAP|, triée par ordre décroissant."""
    return shap_values.abs().mean().sort_values(ascending=False)


def top_factors(shap_row: pd.Series, x_row: pd.Series, k: int = 3) -> list[dict]:
    """Les k variables qui ont le plus pesé sur une prédiction."""
    names = shap_row.abs().sort_values(ascending=False).index[:k]
    return [
        {
            "feature": f,
            "label": FEATURES[f],
            "value": None if pd.isna(x_row[f]) else float(x_row[f]),
            "value_label": describe_value(f, x_row[f]),
            "shap": round(float(shap_row[f]), 4),
            "effect": "augmente le risque" if shap_row[f] > 0 else "diminue le risque",
        }
        for f in names
    ]


def describe_value(feature: str, value: float) -> str:
    """Valeur lisible : « asymptomatique » plutôt que « 4 »."""
    if pd.isna(value):
        return "non mesuré"
    return VALUE_LABELS.get(feature, {}).get(int(value), f"{value:g}")


def verify_explainer(model, explainer, reference: dict, tol: float = 1e-3) -> None:
    """Deux contrôles : reproductibilité des SHAP, et accord entre explainer et modèle."""
    X, expected = reference["inputs"], reference["shap"]
    actual = compute_shap(explainer, X)
    gap = np.abs(actual.to_numpy() - expected.to_numpy()).max()
    if gap > tol:
        raise ExplainerMismatch(f"SHAP différents de ceux de l'entraînement (écart max {gap:.4f})")

    # Additivité : base + somme des SHAP = sortie du modèle (log-odds).
    margin = model.predict(X, output_margin=True)
    base = float(np.ravel(explainer.expected_value)[0])
    gap = np.abs(base + actual.sum(axis=1).to_numpy() - margin).max()
    if gap > tol:
        raise ExplainerMismatch(f"L'explainer ne correspond pas au modèle (écart max {gap:.4f})")


def load_reference(run_id: str) -> dict:
    raw = mlflow.artifacts.load_dict(f"runs:/{run_id}/{SHAP_REFERENCE}")
    return {k: pd.DataFrame(v, columns=COLUMNS, dtype=float) for k, v in raw.items()}


def load_bundle(alias: str = ALIAS) -> Bundle:
    """Charge le modèle et l'explainer en production, et refuse un couple incohérent."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, alias)
    ev = client.get_model_version_by_alias(EXPLAINER_NAME, alias)
    if mv.run_id != ev.run_id:
        raise ExplainerMismatch("Le modèle et l'explainer proviennent de runs différents")

    model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}/{mv.version}")
    explainer = mlflow.shap.load_explainer(f"models:/{EXPLAINER_NAME}/{ev.version}")
    reference = load_reference(mv.run_id)
    verify_explainer(model, explainer, reference)
    return Bundle(model, explainer, reference, mv.run_id, mv.version, ev.version)
