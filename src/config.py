"""Constantes partagées par l'entraînement, l'API et le monitoring."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
BASELINE_PATH = ROOT / "baselines" / "shap_ranking.json"
AUDIT_LOG = Path(os.getenv("AUDIT_LOG", ROOT / "logs" / "predictions.jsonl"))
AUDIT_KEY_FILE = ROOT / ".audit_key"  # créée au premier lancement, jamais versionnée

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT = "heart-risk"
MODEL_NAME = "heart-risk-model"
EXPLAINER_NAME = "heart-risk-explainer"
ALIAS = "champion"  # version servie par l'API
CANDIDATE = "candidate"  # dernière version entraînée, en attente des contrôles

SEED = 42
TEST_SIZE = 0.25
# Probabilité au-delà de laquelle on classe « malade ». 0,5 est un choix par défaut, pas un
# choix clinique : un dépistage privilégierait la sensibilité avec un seuil plus bas.
DECISION_THRESHOLD = 0.5

# Nom technique -> libellé lisible par un clinicien (utilisé dans les réponses de l'API).
FEATURES = {
    "age": "Âge (années)",
    "sex": "Sexe (1 = homme, 0 = femme)",
    "cp": "Type de douleur thoracique (1-4)",
    "trestbps": "Pression artérielle au repos (mmHg)",
    "chol": "Cholestérol sérique (mg/dl)",
    "fbs": "Glycémie à jeun > 120 mg/dl",
    "restecg": "ECG au repos (0-2)",
    "thalach": "Fréquence cardiaque maximale",
    "exang": "Angine induite par l'effort",
    "oldpeak": "Dépression du segment ST à l'effort",
    "slope": "Pente du segment ST (1-3)",
    "ca": "Nombre de vaisseaux colorés (0-3)",
    "thal": "Scintigraphie au thallium (3, 6, 7)",
}
COLUMNS = list(FEATURES)

# Signification des codes UCI, pour que l'explication soit lisible sans la documentation.
VALUE_LABELS = {
    "sex": {0: "femme", 1: "homme"},
    "cp": {1: "angine typique", 2: "angine atypique", 3: "douleur non angineuse", 4: "asymptomatique"},
    "fbs": {0: "non", 1: "oui"},
    "restecg": {0: "normal", 1: "anomalie ST-T", 2: "hypertrophie ventriculaire gauche probable"},
    "exang": {0: "non", 1: "oui"},
    "slope": {1: "ascendante", 2: "plate", 3: "descendante"},
    "thal": {3: "normal", 6: "défaut fixe", 7: "défaut réversible"},
}
