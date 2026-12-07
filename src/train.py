"""Entraîne le modèle, puis enregistre modèle, explainer et résumé SHAP dans MLflow.

python -m src.train
"""

import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import shap
import xgboost
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from src.config import (
    ALIAS,
    BASELINE_PATH,
    CANDIDATE,
    DECISION_THRESHOLD,
    EXPERIMENT,
    EXPLAINER_NAME,
    FEATURES,
    MODEL_NAME,
    ROOT,
    SEED,
    TRACKING_URI,
)
from src.data import data_fingerprint, split_cleveland
from src.explain import SHAP_REFERENCE, compute_shap, global_importance, load_bundle, verify_explainer
from src.shap_gate import compare_rankings, load_baseline

# Petit jeu de données : arbres peu profonds et régularisés.
PARAMS = {
    "n_estimators": 150,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_lambda": 2.0,
}


def build_model(seed: int = SEED) -> XGBClassifier:
    return XGBClassifier(**PARAMS, random_state=seed, n_jobs=1, eval_metric="logloss")


def evaluate(model, X, y) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = proba >= DECISION_THRESHOLD
    return {
        "test_auc": roc_auc_score(y, proba),
        "test_accuracy": accuracy_score(y, pred),
        "test_recall": recall_score(y, pred),
        "test_brier": brier_score_loss(y, proba),
    }


def log_shap_summary(shap_values, X) -> None:
    """Résumé global SHAP : graphique et tableau d'importance."""
    shap.summary_plot(shap_values.to_numpy(), X, feature_names=list(FEATURES.values()), show=False)
    mlflow.log_figure(plt.gcf(), "shap_summary.png")
    (ROOT / "reports").mkdir(exist_ok=True)
    plt.savefig(ROOT / "reports" / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    mlflow.log_dict(global_importance(shap_values).to_dict(), "shap_importance.json")


def train() -> dict:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    X_train, X_test, y_train, y_test = split_cleveland()

    with mlflow.start_run() as run:
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        cv_auc = cross_val_score(build_model(), X_train, y_train, cv=cv, scoring="roc_auc")
        model = build_model().fit(X_train, y_train)
        metrics = {"cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std(), **evaluate(model, X_test, y_test)}

        mlflow.log_params({**PARAMS, "seed": SEED})
        mlflow.log_metrics(metrics)
        mlflow.set_tag("data_sha256", data_fingerprint())

        explainer = shap.TreeExplainer(model)
        shap_train = compute_shap(explainer, X_train)
        reference = {"inputs": X_train, "shap": shap_train}
        verify_explainer(model, explainer, reference)
        log_shap_summary(shap_train, X_train)
        # Référence du test de cohérence et du monitoring de dérive.
        mlflow.log_dict({k: v.to_numpy().tolist() for k, v in reference.items()}, SHAP_REFERENCE)

        mlflow.xgboost.log_model(
            model,
            name="model",
            signature=infer_signature(X_train, model.predict(X_train)),
            registered_model_name=MODEL_NAME,
        )
        # SHAP 0.54 écrit l'attribut `data` mais ne sait pas le relire pour TreeExplainer :
        # sans cette suppression, l'explainer s'enregistre mais devient impossible à charger.
        portable = copy.copy(explainer)
        del portable.data
        mlflow.shap.log_explainer(
            portable,
            name="explainer",
            serialize_model_using_mlflow=False,  # MLflow ne gère ici que sklearn et pytorch
            pip_requirements=[f"shap=={shap.__version__}", f"xgboost=={xgboost.__version__}"],
            registered_model_name=EXPLAINER_NAME,
        )

        # Promotion seulement si le modèle raisonne comme la référence validée.
        # Sans référence, rien n'est promu : il faut d'abord en valider une (shap_gate --update).
        gate = compare_rankings(global_importance(shap_train), load_baseline()) if BASELINE_PATH.exists() else None
        promoted = gate is not None and gate["passed"]
        mlflow.set_tag("shap_gate", "missing_baseline" if gate is None else "passed" if promoted else "failed")
        if gate:
            mlflow.log_metric("shap_rank_spearman", gate["spearman"])

    # Relecture depuis le registre : un explainer illisible ou incohérent n'est jamais promu.
    set_alias(run.info.run_id, CANDIDATE)
    load_bundle(CANDIDATE)
    if promoted:
        set_alias(run.info.run_id, ALIAS)
    return {"run_id": run.info.run_id, "metrics": metrics, "gate": gate, "promoted": promoted}


def set_alias(run_id: str, alias: str) -> None:
    """Place l'alias sur le modèle ET l'explainer du même run."""
    client = MlflowClient()
    for name in (MODEL_NAME, EXPLAINER_NAME):
        version = client.search_model_versions(f"name='{name}' and run_id='{run_id}'")[0].version
        client.set_registered_model_alias(name, alias, version)


if __name__ == "__main__":
    result = train()
    for name, value in result["metrics"].items():
        print(f"{name:14s} {value:.3f}")
    if result["promoted"]:
        print("Promu en production : oui")
    elif result["gate"] is None:
        print("Promu en production : NON (aucune référence : relisez puis lancez python -m src.shap_gate --update)")
    else:
        print("Promu en production : NON (contrôle SHAP échoué)")
