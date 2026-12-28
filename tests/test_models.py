

from typing import Any

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from cogload_ml.models import build_baseline_pipelines


def test_build_baseline_pipeline() -> None:
    # Utilisation d'un dictionnaire
    models = {"dummy": {"strategy": "most_frequent"}, "logistic_regression": {"C": 0.5}}

    pipelines = build_baseline_pipelines(models_cfg=models)

    assert set(pipelines.keys()) == {"dummy", "logistic_regression"}
    assert list(pipelines["logistic_regression"].named_steps) == [
        "imputer",
        "scaler",
        "classifier",
    ]
    assert pipelines["logistic_regression"].named_steps["classifier"].C == 0.5
    assert pipelines["dummy"].named_steps["classifier"].strategy == "most_frequent"

    X = np.array(
        [
            [1, 2, np.nan, 3, 1, 0],
            [4, 2, 4, np.nan, 7, 8],
            [0, 2, 1, 7, 4, 3],
            [10, 3, 4, 7, 5, 3],
        ]
    )


    y = np.array(["N", "I", "T", "T"])


    for name, pipe in pipelines.items():
        assert isinstance(pipe, Pipeline)

        pipe.fit(X=X, y=y)

        preds = pipe.predict(X)
        proba = pipe.predict_proba(X)

        assert isinstance(preds, np.ndarray)
        assert isinstance(proba, np.ndarray)

        assert preds.shape == (len(X),)
        assert proba.shape == (len(X), len(np.unique(y)))

        if name == "dummy":
            # Devrait être que des "T"
            assert np.all(preds == "T")
            assert np.all(proba[:, :2] == 0)
            assert np.all(proba[:, -1] == 1)

        else:
            assert np.isfinite(proba).all()
            assert np.allclose(proba.sum(axis=1), 1.0)
            imputer = pipe.named_steps["imputer"]
            assert np.allclose(imputer.statistics_, np.nanmedian(X, axis=0))

# Decorator to test several cases at once.

@pytest.mark.parametrize(
          "models_cfg",
          [
               {"logistic_regression": {
                    "C": 0.5
               }},
               {"dummy": {
                    "strategy": "most_frequent"
               }},
               {}
          ]
)

def test_build_baseline_pipeline_raise_value_error(models_cfg: dict[str, dict[str, Any]]) -> None:

    with pytest.raises(ValueError):
        build_baseline_pipelines(models_cfg=models_cfg)

    with pytest.raises(ValueError):
            build_baseline_pipelines(models_cfg=models_cfg)

    with pytest.raises(ValueError):
            build_baseline_pipelines(models_cfg=models_cfg)

