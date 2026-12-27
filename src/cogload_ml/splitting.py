"""
Ce script a pour objectif de réaliser le splitting train/test des données en provenance de la fontion load_swell_data.
"""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut


def splitting_cogload(
    groups: pd.Series,
    strategy: Literal["loso", "group_kfold"] = "loso",
    n_splits: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Retourne les paires train/test"""

    if groups.isna().any():
        raise ValueError("Il y a une valeur manquante.")

    n_groups = groups.nunique()

    if n_groups < 2:
        raise ValueError("Il y a moins de 2 groupes.")

    if strategy not in {"loso", "group_kfold"}:
        raise ValueError("La stratégie saisie n'est pas supporté par le script.")
    if strategy == "loso":
        if n_splits is not None:
            raise ValueError(
                "Impossible d'utiliser la méthode loso et entrer une valeur pour n_splits."
            )

        splitter = LeaveOneGroupOut()

    else:
        if n_splits is None:
            raise ValueError(
                "Pour la méthode group_kfold le n_split ne peut être vide."
            )
        if n_splits < 2:
            raise ValueError(
                "Pour la méthode group_kfold le n_split doit être supérieur ou égal à 2."
            )
        if n_splits > n_groups:
            raise ValueError(
                "Pour la méthode group_kfold n_split doit être inférieur à n_groups."
            )

        splitter = GroupKFold(n_splits=n_splits)

    return list(splitter.split(groups, groups=groups))
