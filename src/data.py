"""Chargement des données UCI Heart Disease."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import COLUMNS, DATA_DIR, SEED, TEST_SIZE
from src.download_data import sha256

SITES = ("cleveland", "hungarian", "switzerland", "va")


def load_site(site: str = "cleveland") -> tuple[pd.DataFrame, pd.Series]:
    """Retourne (X, y) pour un hôpital. y = 1 si une sténose coronarienne est présente."""
    df = pd.read_csv(DATA_DIR / f"{site}.csv", header=None, names=[*COLUMNS, "num"], na_values="?")
    # Un cholestérol ou une pression de 0 est impossible : c'est une valeur manquante déguisée.
    df[["chol", "trestbps"]] = df[["chol", "trestbps"]].replace(0, float("nan"))
    return df[COLUMNS].astype(float), (df["num"] > 0).astype(int)


def split_cleveland(seed: int = SEED):
    """Découpage stratifié (X_train, X_test, y_train, y_test)."""
    X, y = load_site("cleveland")
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)


def data_fingerprint(site: str = "cleveland") -> str:
    """Empreinte SHA-256 du fichier, enregistrée dans MLflow pour la traçabilité."""
    return sha256((DATA_DIR / f"{site}.csv").read_bytes())
