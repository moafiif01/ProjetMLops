"""Le contrôle de classement SHAP accepte-t-il les bons modèles et rejette-t-il les mauvais ?

python -m experiments.gate_calibration
"""

import numpy as np
import pandas as pd
import shap

from src.config import ROOT
from src.data import split_cleveland
from src.explain import compute_shap, global_importance
from src.shap_gate import compare_rankings, load_baseline
from src.train import build_model

REPEATS = 60
# Les seuils ont été choisis lors d'essais exploratoires sur les graines 100 à 159.
# On les valide ici sur des graines jamais utilisées, pour ne pas surestimer leur qualité.
FIRST_SEED = 1000
SCENARIOS = {
    "Autre graine aléatoire": "légitime",
    "Autre découpage des patients": "légitime",
    "10 % d'étiquettes fausses": "dégradé",
    "25 % d'étiquettes fausses": "dégradé",
    "Colonnes ca et chol inversées": "défectueux",
    "Étiquettes mélangées": "défectueux",
}


def make_data(scenario: str, seed: int):
    rng = np.random.default_rng(seed)
    X, _, y, _ = split_cleveland(seed) if "découpage" in scenario else split_cleveland()
    X, y = X.copy(), y.copy()
    if "fausses" in scenario:
        flipped = rng.choice(len(y), int(int(scenario[:2]) / 100 * len(y)), replace=False)
        y.iloc[flipped] = 1 - y.iloc[flipped]
    elif "inversées" in scenario:
        X[["ca", "chol"]] = X[["chol", "ca"]].to_numpy()
    elif "mélangées" in scenario:
        y = pd.Series(rng.permutation(y), index=y.index)
    return X, y


def main() -> None:
    baseline, rows = load_baseline(), []
    for scenario, kind in SCENARIOS.items():
        passed = []
        for seed in range(FIRST_SEED, FIRST_SEED + REPEATS):
            X, y = make_data(scenario, seed)
            explainer = shap.TreeExplainer(build_model(seed).fit(X, y))
            passed.append(compare_rankings(global_importance(compute_shap(explainer, X)), baseline)["passed"])
        rows.append({"scenario": scenario, "type": kind, "taux_acceptation": np.mean(passed)})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(ROOT / "reports" / "gate_calibration.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
