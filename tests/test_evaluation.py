"""Testing functions of evaluation.py"""

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from cogload_ml.evaluation import evaluate_pipelines
from cogload_ml.models import build_baseline_pipelines
from cogload_ml.splitting import splitting_cogload

# Dataset fictif

data_dict: dict[str, Any] = {
    "PP": ["PP1"] * 3 + ["PP2"] * 3 + ["PP3"] * 3 + ["PP4"] * 3,
    "Blok": [1] * 12,
    "Condition": ["N", "I", "T"] * 4,
    "timestamp": ["20120918T131600000"] * 12,
    "SnMouseAct": [
        45.0,
        8.0,
        45.9,
        23.0,
        12.0,
        34.5,
        50.0,
        15.0,
        29.0,
        41.0,
        19.0,
        33.0,
    ],
    "avgDepth(avg)": [
        2004.5,
        837.4,
        3748.2,
        3493.2,
        1900.0,
        2100.5,
        1850.0,
        2200.1,
        2050.0,
        1950.3,
        2300.0,
        2150.8,
    ],
    "HR": [np.nan, 87.0, 74.0, 80.0, 72.0, 91.0, 68.0, np.nan, 79.0, 85.0, 77.0, 82.0],
}

DEFAULT_MODELS_CFG: dict[str, dict[str, str]] = {
    "dummy": {"strategy": "most_frequent"},
    "logistic_regression": {"C": 0.5},
}

data_test = pd.DataFrame(data=data_dict)

# Fonctions de test


def test_evaluate_pipelines() -> None:

    groups = data_test["PP"]
    X = data_test.drop(columns=["PP", "Blok", "Condition", "timestamp"])
    y = data_test["Condition"]

    splits = splitting_cogload(groups=groups, strategy="loso")
    pipeline = build_baseline_pipelines(models_cfg=DEFAULT_MODELS_CFG)

    results = evaluate_pipelines(
        X=X, y=y, groups=groups, pipelines=pipeline, splits=splits
    )

    assert set(results.keys()) == {"dummy", "logistic_regression"}

    for res in results.values():
        assert isinstance(res, dict)
        assert set(res.keys()) == {"split_results", "split_summary"}

        folds = res["split_results"]
        assert len(folds) == 4

        for fold in folds:
            assert 0.0 <= fold["balanced_accuracy"] <= 1.0
            assert 0.0 <= fold["f1_score"] <= 1.0
            assert fold["log_loss"] >= 0.0
            assert np.isfinite(fold["log_loss"])

        summary = res["split_summary"]
        for metric in ("balanced_accuracy", "f1_score", "log_loss"):
            assert set(summary[metric].keys()) == {"avg", "sd"}
            values = [fold[metric] for fold in folds]
            assert summary[metric]["avg"] == pytest.approx(np.mean(values))
            assert summary[metric]["sd"] == pytest.approx(np.std(values))

    assert isinstance(json.dumps(results), str)


def test_evaluate_pipelines_does_not_mutate_pipeline() -> None:

    groups = data_test["PP"]
    X = data_test.drop(columns=["PP", "Blok", "Condition", "timestamp"])
    y = data_test["Condition"]

    splits = splitting_cogload(groups=groups, strategy="loso")
    pipeline = build_baseline_pipelines(models_cfg=DEFAULT_MODELS_CFG)
    evaluate_pipelines(X=X, y=y, groups=groups, pipelines=pipeline, splits=splits)

    for pipe in pipeline.values():
        with pytest.raises(NotFittedError):
            check_is_fitted(pipe)


def test_evaluate_pipelines_not_raise_value_error() -> None:

    groups = data_test["PP"]
    X = data_test.drop(columns=["PP", "Blok", "Condition", "timestamp"])
    y = data_test["Condition"]

    splits = splitting_cogload(groups=groups, strategy="loso")
    pipeline = build_baseline_pipelines(models_cfg=DEFAULT_MODELS_CFG)

    # Objets réutilisés

    splits = splitting_cogload(groups=groups, strategy="loso")
    pipeline = build_baseline_pipelines(models_cfg=DEFAULT_MODELS_CFG)

    with pytest.raises(ValueError):
        evaluate_pipelines(
            X=X.iloc[:-1], y=y, groups=groups, pipelines=pipeline, splits=splits
        )

    with pytest.raises(ValueError):
        evaluate_pipelines(X=X, y=y, groups=groups, pipelines=pipeline, splits=[])

    with pytest.raises(ValueError):
        evaluate_pipelines(
            X=X.iloc[0:0],
            y=y.iloc[0:0],
            groups=groups.iloc[0:0],
            pipelines=pipeline,
            splits=splits,
        )

    with pytest.raises(ValueError):
        evaluate_pipelines(X=X, y=y, groups=groups, pipelines={}, splits=splits)
