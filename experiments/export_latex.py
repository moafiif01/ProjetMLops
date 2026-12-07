"""Écrit les résultats dans docs/report/generated/resultats.tex.

Le rapport LaTeX lit ses chiffres dans ce fichier : après un nouvel entraînement ou une
nouvelle expérience, relancer ce script suffit à mettre le rapport à jour.

    python -m experiments.export_latex
"""

import json

import pandas as pd
from mlflow import MlflowClient

from experiments.early_warning import SCENARIOS
from src.config import COLUMNS, DECISION_THRESHOLD, ROOT
from src.data import split_cleveland
from src.explain import compute_shap, load_bundle, top_factors

OUT = ROOT / "docs" / "report" / "generated" / "resultats.tex"
REPORTS = ROOT / "reports"

STATUS_LABELS = {"OK": "OK", "VIGILANCE": "Vigilance", "ALERTE": "Alerte"}

# Intensité de dérive présentée dans le tableau du rapport, par scénario.
SHOWN_LEVEL = dict(zip(SCENARIOS, [0.3, 0.3, 0.75, 1.0, 1.0], strict=True))
ROW_LABELS = [
    "30\\,\\% de patients d'un autre hôpital",
    "Examens \\texttt{ca} et \\texttt{thal} manquants (30\\,\\%)",
    "Fréquence cardiaque sous-estimée de 30\\,bpm",
    "Glycémie recodée pour tous (contrôle négatif)",
    "60\\,\\% des sains reclassés malades (concept)",
]


def num(x: float, digits: int = 3) -> str:
    """Nombre au format français : 0,905."""
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x: float) -> str:
    return f"{round(100 * x)}\\,\\%"


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def model_macros() -> list[str]:
    bundle = load_bundle()
    metrics = MlflowClient().get_run(bundle.run_id).data.metrics
    X_train, X_test, _, _ = split_cleveland()
    return [
        macro("nTrain", str(len(X_train))),
        macro("nTest", str(len(X_test))),
        macro("seuilDecision", num(DECISION_THRESHOLD, 1)),
        macro("cvAuc", num(metrics["cv_auc_mean"])),
        macro("cvAucStd", num(metrics["cv_auc_std"])),
        macro("testAuc", num(metrics["test_auc"])),
        macro("testAccuracy", num(metrics["test_accuracy"])),
        macro("testRecall", num(metrics["test_recall"])),
        macro("testBrier", num(metrics["test_brier"])),
        macro("modelVersion", str(bundle.model_version)),
        macro("runId", f"\\texttt{{{bundle.run_id[:8]}}}"),
    ]


def drift_macros() -> list[str]:
    lines, rows = [], []
    for site, label in [("cleveland", "Cleveland, patients jamais vus"), ("hungarian", "Hôpital hongrois")]:
        d = json.loads((REPORTS / f"drift_{site}.json").read_text(encoding="utf-8"))
        top = max(d["features"], key=lambda f: d["features"][f]["psi"])
        rows.append(
            f"{label} & {d['n_current']} & {num(d['weighted_psi'], 2)} & {num(d['p_value'])} & "
            f"\\texttt{{{top}}} & {STATUS_LABELS[d['status']]} \\\\"
        )
        if site == "cleveland":
            lines.append(macro("cholPsiCleveland", num(d["features"]["chol"]["psi"], 2)))
    lines.append(macro("driftRows", "\n".join(rows)))
    return lines


def gate_macros() -> list[str]:
    table = pd.read_csv(REPORTS / "gate_calibration.csv")
    rows = [
        f"{r.scenario.replace(' %', '\\,\\%')} & {r.type} & {pct(r.taux_acceptation)} \\\\" for r in table.itertuples()
    ]
    rate = dict(zip(table["scenario"], table["taux_acceptation"], strict=True))
    return [
        macro("gateRows", "\n".join(rows)),
        macro("gateResplit", pct(rate["Autre découpage des patients"])),
        macro("gateNoiseTen", pct(rate["10 % d'étiquettes fausses"])),
    ]


def early_warning_macros() -> list[str]:
    table = pd.read_csv(REPORTS / "early_warning.csv")
    rows = []
    for (scenario, level), label in zip(SHOWN_LEVEL.items(), ROW_LABELS, strict=True):
        r = table[(table["scenario"] == scenario) & (table["niveau"] == level)].iloc[0]
        rows.append(f"{label} & {pct(r.entrees)} & {pct(r.predictions)} & {pct(r.shap)} & {pct(r.erreur)} \\\\")

    def at(scenario_index: int, level: float) -> pd.Series:
        name = list(SCENARIOS)[scenario_index]
        return table[(table["scenario"] == name) & (table["niveau"] == level)].iloc[0]

    false_alarm = table[table["niveau"] == 0][["entrees", "predictions", "shap", "erreur"]].mean()
    exams, control, concept = at(1, 0.3), at(3, 1.0), at(4, 1.0)
    return [
        macro("warningRows", "\n".join(rows)),
        macro("examsShap", pct(exams.shap)),
        macro("examsFlip", pct(exams.changement_avis)),
        macro("examsError", pct(exams.erreur)),
        macro("controlInputs", pct(control.entrees)),
        macro("controlShap", pct(control.shap)),
        macro("conceptShap", pct(concept.shap)),
        macro("conceptError", pct(concept.erreur)),
        macro("falseAlarmShap", pct(false_alarm.shap)),
    ]


# Patient d'exemple de la documentation de l'API.
EXAMPLE = {
    "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
    "thalach": 120, "exang": 1, "oldpeak": 2.3, "slope": 2, "ca": 2, "thal": 7,
}  # fmt: skip


def example_response() -> str:
    """Réponse de /predict pour le patient d'exemple, calculée par le modèle en production."""
    bundle = load_bundle()
    X = pd.DataFrame([EXAMPLE], columns=COLUMNS).astype(float)
    shap_row = compute_shap(bundle.explainer, X).iloc[0]
    response = {
        "probability": round(float(bundle.model.predict_proba(X)[0, 1]), 4),
        "top_factors": [
            {k: f[k] for k in ("label", "value", "value_label", "shap", "effect")}
            for f in top_factors(shap_row, X.iloc[0])
        ],
        "missing_exams": [],
        "model_version": bundle.model_version,
        "explainer_version": bundle.explainer_version,
    }
    # Une ligne par facteur, pour un extrait compact dans le rapport.
    factors = ",\n".join(f"    {json.dumps(f, ensure_ascii=False)}" for f in response.pop("top_factors"))
    body = json.dumps(response, indent=2, ensure_ascii=False)
    return body.replace('  "missing_exams"', '  "top_factors": [\n' + factors + '\n  ],\n  "missing_exams"', 1)


def main() -> None:
    lines = ["% Fichier généré par experiments/export_latex.py : ne pas modifier à la main."]
    lines += model_macros() + drift_macros() + gate_macros() + early_warning_macros()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT.parent / "exemple_predict.json").write_text(example_response() + "\n", encoding="utf-8")
    print(f"Résultats écrits dans {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
