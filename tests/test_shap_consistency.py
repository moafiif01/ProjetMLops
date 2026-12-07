"""L'explainer rechargé depuis MLflow explique-t-il comme à l'entraînement ?"""

import numpy as np
import pandas as pd
import pytest
import shap

from src.data import split_cleveland
from src.explain import ExplainerMismatch, compute_shap, global_importance, verify_explainer
from src.shap_gate import compare_rankings, load_baseline
from src.train import build_model


def test_loaded_explainer_reproduces_training_shap(bundle):
    actual = compute_shap(bundle.explainer, bundle.reference["inputs"])
    np.testing.assert_allclose(actual, bundle.reference["shap"], atol=1e-4)


def test_shap_values_sum_to_model_output(bundle):
    _, X_test, _, _ = split_cleveland()
    total = compute_shap(bundle.explainer, X_test).sum(axis=1) + float(np.ravel(bundle.explainer.expected_value)[0])
    np.testing.assert_allclose(total, bundle.model.predict(X_test, output_margin=True), atol=1e-3)


def test_mismatched_explainer_is_rejected(bundle):
    """Un explainer construit sur un autre modèle ne doit jamais passer."""
    X_train, _, y_train, _ = split_cleveland(seed=1)
    other = shap.TreeExplainer(build_model(seed=1).fit(X_train, y_train))
    with pytest.raises(ExplainerMismatch):
        verify_explainer(bundle.model, other, bundle.reference)


def test_ranking_gate_accepts_current_model(bundle):
    assert compare_rankings(global_importance(bundle.reference["shap"]), load_baseline())["passed"]


def test_ranking_gate_blocks_model_trained_on_shuffled_labels():
    X_train, _, y_train, _ = split_cleveland()
    shuffled = pd.Series(np.random.default_rng(0).permutation(y_train), index=y_train.index)
    explainer = shap.TreeExplainer(build_model().fit(X_train, shuffled))
    assert not compare_rankings(global_importance(compute_shap(explainer, X_train)), load_baseline())["passed"]


def test_no_promotion_without_validated_baseline(bundle, tmp_path, monkeypatch):
    import src.train as train_module

    monkeypatch.setattr(train_module, "BASELINE_PATH", tmp_path / "absente.json")
    assert train_module.train()["promoted"] is False
