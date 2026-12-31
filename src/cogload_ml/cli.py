import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from cogload_ml.evaluation import evaluate_pipelines
from cogload_ml.io import load_swell_data
from cogload_ml.models import build_baseline_pipelines
from cogload_ml.splitting import splitting_cogload


def run_experiment(config_path: Path) -> dict[str, Any]:

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Filtrage des conditions

    df = load_swell_data(data_dir=Path(cfg["data"]["path"]))

    cfg_target_cols = cfg["data"]["target_col"]
    cfg_target_classes = cfg["data"]["target_classes"]
    cfg_strategy = cfg["splitting"]["strategy"]
    cfg_n_plits = cfg["splitting"]["n_splits"]

    df = df[df[cfg_target_cols].isin(cfg_target_classes)].reset_index(drop=True)

    X = df.drop(columns=cfg["data"]["meta_cols"])
    y = df[cfg_target_cols]

    splits = splitting_cogload(
        groups=df[cfg["data"]["group_col"]], strategy=cfg_strategy, n_splits=cfg_n_plits
    )

    pipe = build_baseline_pipelines(models_cfg=cfg["models"])

    results = evaluate_pipelines(
        X=X, y=y, groups=df[cfg["data"]["group_col"]], splits=splits, pipelines=pipe
    )

    output_dir = Path(cfg["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for name, res in results.items():
        print(f"\n--- {name} ---")
        for metric, stats in res["split_summary"].items():
            print(f"  {metric}: {stats['avg']:.4f} +/- {stats['sd']:.4f}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser("Exécuter l'expérience cog-load-ml.")
    parser.add_argument(
        "--config",
        type=Path,
        default="/configs/baseline.yaml",
        help="Saisissez le chemin vers votre configuration YAML contenant les propriété du modèle désiré.",
    )
    args = parser.parse_args()
    run_experiment(args.config)


if __name__ == "__main__":
    main()
