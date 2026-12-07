# Prédiction explicable du risque cardiaque

Ce projet prédit le risque de maladie coronarienne et accompagne chaque prédiction de ses trois principaux facteurs SHAP. L'explainer SHAP est traité comme un composant à part entière : il est versionné, testé et surveillé au même titre que le modèle.

> Projet pédagogique (ENSAM Rabat, module MLOps et Cloud computing). Ne pas utiliser pour soigner des patients.

Le rapport complet est dans [docs/report/rapport.pdf](docs/report/rapport.pdf).

## Démarrage

Avec Python 3.12 :

```bash
pip install -r requirements.txt
python -m src.train
uvicorn src.app:app
```

La page http://localhost:8000/docs permet ensuite d'essayer `/predict` avec un patient d'exemple. La réponse contient la probabilité, les trois facteurs SHAP (libellé, valeur, signification, sens de l'effet), les examens manquants et les versions du modèle et de l'explainer.

## La dérive des explications prévient-elle à l'avance ?

**Oui, si la population ou les mesures changent. Non, si c'est la définition de la maladie qui change.**

![Part des lots déclenchant une alarme selon la surveillance utilisée](reports/early_warning.png)

- La surveillance SHAP donne l'alarme bien avant que le taux d'erreur ne devienne anormal.
- Surveiller directement les données d'entrée réagit encore plus tôt, mais alerte aussi pour des changements sans effet sur le modèle.
- Si le critère de diagnostic change, SHAP ne voit rien. Il faut continuer à comparer les prédictions aux diagnostics confirmés.

Les chiffres, le protocole et les limites sont dans le [rapport](docs/report/rapport.pdf).

## Pipeline

```mermaid
flowchart LR
    A[Données UCI] --> B[Entraînement]
    B --> C[MLflow : modèle + explainer<br/>alias « candidate »]
    C --> D{Explainer relu et cohérent ?<br/>Classement SHAP stable ?}
    D -- oui --> E[Alias « champion »]
    D -- non --> F[Promotion bloquée]
    E --> G[API /predict]
    G --> H[Journal d'audit]
    H --> I[Rapport de dérive SHAP]
```

| Étape | Commande |
|---|---|
| Télécharger et vérifier les données | `python -m src.download_data` |
| Contrôle du classement SHAP du candidat | `python -m src.shap_gate` |
| Accepter un nouveau classement (à relire avant fusion) | `python -m src.shap_gate --update` |
| Dérive sur les 200 dernières prédictions de l'API | `python -m monitoring.drift_report` |
| Dérive sur un autre hôpital | `python -m monitoring.drift_report --site hungarian` |
| Tests | `pytest` |
| Consulter les versions dans MLflow | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |

La [CI](.github/workflows/ci.yml) réentraîne le modèle à chaque push et échoue si le classement SHAP change ou si l'explainer rechargé ne redonne pas les mêmes valeurs.

## Reproduire le rapport

```bash
python -m experiments.gate_calibration   # validation du contrôle de classement (~6 min)
python -m experiments.early_warning      # expérience d'alerte précoce (~4 min)
python -m monitoring.drift_report --site cleveland
python -m monitoring.drift_report --site hungarian
python -m experiments.export_latex       # écrit les chiffres pour le rapport
cd docs/report && tectonic rapport.tex
```

Les tableaux, les figures et les chiffres de résultats du rapport LaTeX sont lus dans `docs/report/generated/` et `reports/`. Seuls deux chiffres d'essais exploratoires cités dans le texte (seuils initiaux rejetant 58 % des modèles, AUC de 0,909 du modèle aux colonnes inversées) n'y figurent pas.

## Organisation

```text
src/            entraînement, API, explications SHAP, contrôle de classement, données
monitoring/     PSI, KS et rapport de dérive (Evidently)
tests/          cohérence SHAP, API, dérive
experiments/    expériences du rapport et export des résultats
baselines/      classement SHAP de référence
data/raw/       données UCI de quatre hôpitaux
reports/        résultats et figures
docs/report/    rapport LaTeX
```

## Conformité médicale

| Enjeu | Ce que fait le projet |
|---|---|
| Confidentialité | Le journal ne contient aucune mesure clinique brute, mais une empreinte HMAC des données et les valeurs SHAP. Celles-ci restent des données de santé à protéger. |
| Traçabilité | Chaque prédiction enregistre sa date, son identifiant et les versions du modèle et de l'explainer. |
| Contrôle humain | L'API fournit une probabilité et ses raisons, jamais une décision. Elle signale les examens manquants. |
| Réglementation | Un usage réel relèverait de la loi 09-08 (données personnelles) et de la loi 84-12 (dispositifs médicaux). |

La clé HMAC est lue dans la variable `AUDIT_KEY`, ou générée aléatoirement dans `.audit_key` au premier lancement (fichier jamais versionné). En usage réel, il faudrait aussi une authentification, du chiffrement et une validation clinique.

## Données

[UCI Heart Disease](https://doi.org/10.24432/C52P4X), Janosi, Steinbrunn, Pfisterer et Detrano (1989), licence CC BY 4.0. Le modèle est entraîné sur Cleveland (303 patients). Les autres hôpitaux servent uniquement à tester la dérive.
