"""La dérive des SHAP prévient-elle avant que le modèle ne se trompe ?

On compare quatre surveillances sur des lots de 50 patients, pour une dérive croissante.
Toutes ont le même taux de fausses alarmes théorique (5 %). Chaque répétition réentraîne
un modèle sur un autre découpage des patients.

    python -m experiments.early_warning
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import binomtest
from sklearn.model_selection import cross_val_predict

from monitoring.stats import drift_test
from src.config import DECISION_THRESHOLD, ROOT
from src.data import load_site, split_cleveland
from src.explain import compute_shap, global_importance
from src.train import build_model

REPEATS, BATCH, N_PERM, ALPHA = 60, 50, 199, 0.05
LEVELS = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
MONITORS = {
    "entrees": "Entrées (PSI)",
    "predictions": "Prédictions (PSI)",
    "shap": "SHAP (PSI pondéré)",
    "erreur": "Taux d'erreur (étiquettes requises)",
}


def other_hospital(X, y, level, rng):
    """Une part des patients vient de l'hôpital hongrois (données réelles)."""
    X_h, y_h = load_site("hungarian")
    n = round(level * len(X))
    pick = rng.choice(len(X_h), n, replace=False)
    return (
        pd.concat([X.iloc[n:], X_h.iloc[pick]], ignore_index=True),
        pd.concat([y.iloc[n:], y_h.iloc[pick]], ignore_index=True),
    )


def missing_exams(X, y, level, rng):
    """La fluoroscopie et la scintigraphie ne sont plus systématiques."""
    X.loc[rng.random(len(X)) < level, ["ca", "thal"]] = np.nan
    return X, y


def heart_rate_bias(X, y, level, rng):
    """Le protocole d'effort change : fréquence maximale sous-estimée jusqu'à 40 bpm."""
    X["thalach"] -= 40 * level
    return X, y


def irrelevant_feature(X, y, level, rng):
    """Contrôle négatif : la glycémie, presque ignorée par le modèle, change de codage."""
    X.loc[rng.random(len(X)) < level, "fbs"] = 1.0
    return X, y


def concept_drift(X, y, level, rng):
    """Le critère diagnostique s'élargit : mêmes patients, étiquettes différentes."""
    return X, y.mask((y == 0) & (rng.random(len(y)) < 0.6 * level), 1)


SCENARIOS = {
    "Patients d'un autre hôpital (réel)": other_hospital,
    "Examens ca et thal manquants (simulé)": missing_exams,
    "Biais de fréquence cardiaque (simulé)": heart_rate_bias,
    "Contrôle négatif : glycémie (simulé)": irrelevant_feature,
    "Dérive de concept : étiquettes (simulé)": concept_drift,
}


def one_repeat(seed: int) -> list[dict]:
    X_train, X_test, y_train, y_test = split_cleveland(seed)
    model = build_model(seed).fit(X_train, y_train)
    explainer = shap.TreeExplainer(model)
    shap_ref = compute_shap(explainer, X_train)
    weights = global_importance(shap_ref)
    base_error = np.mean(cross_val_predict(build_model(seed), X_train, y_train, cv=5) != y_train)
    proba_ref = pd.DataFrame({"p": model.predict_proba(X_train)[:, 1]})

    rows = []
    for s, (name, drift) in enumerate(SCENARIOS.items()):
        for level in LEVELS:
            rng = np.random.default_rng([seed, s, int(level * 100)])
            idx = rng.choice(len(X_test), BATCH, replace=False)
            clean, y_clean = X_test.iloc[idx].reset_index(drop=True), y_test.iloc[idx].reset_index(drop=True)
            X, y = drift(clean.copy(), y_clean.copy(), level, rng)

            proba = model.predict_proba(X)[:, 1]
            pred = (proba >= DECISION_THRESHOLD).astype(int)
            errors = int((pred != y).sum())
            test = {"n_perm": N_PERM, "seed": seed}
            p_values = {
                "entrees": drift_test(X_train, X, **test).p_value,
                "predictions": drift_test(proba_ref, pd.DataFrame({"p": proba}), **test).p_value,
                "shap": drift_test(shap_ref, compute_shap(explainer, X), weights, **test).p_value,
                "erreur": binomtest(errors, BATCH, base_error, alternative="greater").pvalue,
            }
            same_patients = drift is not other_hospital
            rows.append(
                {
                    "scenario": name,
                    "niveau": level,
                    **{k: p <= ALPHA for k, p in p_values.items()},
                    "taux_erreur": errors / BATCH,
                    "changement_avis": np.mean(pred != model.predict(clean)) if same_patients else np.nan,
                }
            )
    return rows


def plot(table: pd.DataFrame, path) -> None:
    colors = {"entrees": "#4a3aa7", "predictions": "#eda100", "shap": "#2a78d6", "erreur": "#e34948"}
    styles = {"entrees": ":", "predictions": "-.", "shap": "-", "erreur": "--"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, SCENARIOS, strict=False):
        d = table[table["scenario"] == name]
        for key, label in MONITORS.items():
            ax.plot(d["niveau"], d[key], styles[key], color=colors[key], lw=2, marker="o", ms=5, label=label)
        ax.axhline(ALPHA, color="#dddddd", lw=1, zorder=0)
        ax.set_title(name, fontsize=10.5, loc="left", color="#191919")
        ax.set_ylim(-0.03, 1.03)
        ax.yaxis.set_major_formatter("{x:.0%}")
        ax.tick_params(colors="#666666", labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles, labels, loc="center", frameon=False, fontsize=10.5, handlelength=3.5)
    fig.supxlabel("Intensité de la dérive", fontsize=10.5, color="#666666")
    fig.supylabel("Part des lots déclenchant l'alarme", fontsize=10.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    rows = [r for seed in range(REPEATS) for r in one_repeat(seed)]
    table = pd.DataFrame(rows).groupby(["scenario", "niveau"], sort=False).mean().reset_index().round(3)
    table.to_csv(ROOT / "reports" / "early_warning.csv", index=False)
    plot(table, ROOT / "reports" / "early_warning.png")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
