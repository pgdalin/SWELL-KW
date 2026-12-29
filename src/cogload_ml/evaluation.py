"""Évaluation des modèles"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline


def evaluate_pipelines(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    pipelines: dict[str, Pipeline],
) -> dict[str, Any]:

    if not (len(X) == len(y) == len(groups)):
        raise ValueError("Il existe un problème de dimensionnement de X, y, ou groups.")

    if not splits:
        raise ValueError("L'élement splits est vide !")

    if not pipelines:
        raise ValueError("L'élement pipeline est vide !")

    if groups.empty:
        raise ValueError("L'élement groups est vide !")

    final_results: dict[str, dict[str, Any]] = {}

    for name, pipeline in pipelines.items():
        split_results: list[dict[str, Any]] = []

        for index, (train_idx, test_idx) in enumerate(splits):
            model = clone(pipeline)

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            model = model.fit(X_train, y_train)

            y_preds = model.predict(X_test)
            y_probs = model.predict_proba(X_test)

            accuracy_score_results = balanced_accuracy_score(y_test, y_preds)
            f1_score_results = f1_score(
                y_test, y_preds, average="macro", zero_division=0
            )
            log_loss_results = log_loss(y_test, y_probs, labels=list(model.classes_))

            results = {
                "fold": index,
                "test_groups": sorted(groups.iloc[test_idx].unique().tolist()),
                "balanced_accuracy": float(accuracy_score_results),
                "f1_score": float(f1_score_results),
                "log_loss": float(log_loss_results),
            }

            split_results.append(results)

        metrics: list[str] = ["balanced_accuracy", "f1_score", "log_loss"]

        values: dict[str, list[float]] = {
            m: [fold[m] for fold in split_results] for m in metrics
        }

        split_summary: dict[str, dict[str, float]] = {
            m: {"avg": float(np.mean(value)), "sd": float(np.std(value))}
            for m, value in values.items()
        }

        final_results[name] = {
            "split_results": split_results,
            "split_summary": split_summary,
        }

    return final_results
