"""Statistiques de dérive : PSI, KS et test de permutation.

Les seuils usuels du PSI (0,1 / 0,2) supposent de grands échantillons. Sur un lot de
50 patients, le seul hasard produit déjà un PSI de cet ordre. On calcule donc une
p-value par permutation plutôt que de comparer le PSI à un seuil fixe.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

BINS = 5


@dataclass
class DriftResult:
    score: float  # moyenne pondérée des PSI
    p_value: float  # probabilité d'un score au moins aussi élevé sans dérive
    psi: pd.Series  # PSI par variable


def _one_hot_bins(values: np.ndarray, bins: int) -> np.ndarray:
    """Découpe en quantiles ; les valeurs manquantes forment une classe à part."""
    missing = np.isnan(values)
    present = values[~missing]
    cuts = np.unique(np.quantile(present, np.linspace(0, 1, bins + 1)[1:-1])) if present.size else []
    codes = np.where(missing, len(cuts) + 1, np.digitize(values, cuts))
    codes = np.unique(codes, return_inverse=True)[1]
    return np.eye(codes.max() + 1)[codes]


def _psi(ref_counts: np.ndarray, cur_counts: np.ndarray) -> np.ndarray:
    """PSI sur le dernier axe, avec lissage pour éviter les classes vides."""
    k = ref_counts.shape[-1]
    p = (ref_counts + 0.5) / (ref_counts.sum(-1, keepdims=True) + 0.5 * k)
    q = (cur_counts + 0.5) / (cur_counts.sum(-1, keepdims=True) + 0.5 * k)
    return ((q - p) * np.log(q / p)).sum(-1)


def drift_test(
    ref: pd.DataFrame,
    cur: pd.DataFrame,
    weights: pd.Series | None = None,
    n_perm: int = 999,
    seed: int = 0,
    bins: int = BINS,
) -> DriftResult:
    """Compare deux échantillons. Les classes sont définies sur les données réunies,
    donc inchangées par permutation : le test reste valide pour de petits lots."""
    w = np.ones(ref.shape[1]) if weights is None else weights[ref.columns].to_numpy(float)
    w = w / w.sum()
    pooled = np.vstack([ref.to_numpy(float), cur.to_numpy(float)])
    n, n_ref = len(pooled), len(ref)

    # Ligne 0 : appartenance réelle au lot courant ; lignes suivantes : permutations.
    rng = np.random.default_rng(seed)
    member = np.zeros((n_perm + 1, n))
    member[0, n_ref:] = 1
    member[1:] = rng.permuted(np.tile(member[0], (n_perm, 1)), axis=1)

    psi = np.empty((n_perm + 1, ref.shape[1]))
    for j in range(ref.shape[1]):
        onehot = _one_hot_bins(pooled[:, j], bins)
        cur_counts = member @ onehot
        psi[:, j] = _psi(onehot.sum(0) - cur_counts, cur_counts)

    scores = psi @ w
    p_value = (1 + np.sum(scores[1:] >= scores[0] - 1e-12)) / (n_perm + 1)
    return DriftResult(float(scores[0]), float(p_value), pd.Series(psi[0], index=ref.columns))


def ks_table(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    """Statistique KS par variable, p-values corrigées par Bonferroni."""
    rows = {c: ks_2samp(ref[c], cur[c]) for c in ref.columns}
    return pd.DataFrame(
        {
            "ks": {c: r.statistic for c, r in rows.items()},
            "ks_p_bonferroni": {c: min(1.0, r.pvalue * len(rows)) for c, r in rows.items()},
        }
    )
