from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_baseline_pipelines(models_cfg: dict[str, Any]) -> dict[str, Pipeline]:

    required_keys = {"dummy", "logistic_regression"}
    missing_keys = required_keys - models_cfg.keys()
    if missing_keys:
        raise ValueError(
            f"Les clefs suivantes sont manquantes : {sorted(missing_keys)}"
        )

    # Construction du pipeline de base
    dummy_model = DummyClassifier(**models_cfg["dummy"])
    logistic_model = LogisticRegression(**models_cfg["logistic_regression"])

    # Pipeline du dummy classifier
    dummy_pipeline = Pipeline(steps=[("classifier", dummy_model)])

    # Pipeline de la régression logistique
    logistic_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", logistic_model),
        ]
    )
    # On retourn un dictionnaire contenant les deux modèles.
    return {"dummy": dummy_pipeline, "logistic_regression": logistic_pipeline}
