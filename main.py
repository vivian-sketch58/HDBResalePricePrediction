"""
Entry point for the HDB Resale Price Prediction pipeline.

Loads a YAML config, orchestrates the full ML workflow (data loading,
cleaning, model selection, hyperparameter tuning, cross-validation, and
final evaluation), and writes all output artifacts to a configurable
directory.

Run with:
    python main.py --config src/config.yaml --output-dir outputs/
"""
# Standard library imports
import argparse
import logging
from pathlib import Path
from typing import Any, Dict

# Third-party imports
import yaml

# Local application/library specific imports
from src.data_preparation import DataPreparation
from src.model_training import ModelTraining
from src.reporting import Reporting

logger = logging.getLogger(__name__)


def _setup_logging(output_dir: str) -> None:
    """Configure root logger with timestamps, module names, and a file sink."""
    fmt = logging.Formatter("%(asctime)s %(levelname)-8s [%(name)s] %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(fmt)

    log_path = Path(output_dir) / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(file_handler)
    logger.info("Logging to '%s'.", log_path)


def validate_config(config: Dict[str, Any]) -> None:
    """Raise a descriptive error if the config is missing keys or has wrong types."""
    required_types = {
        "file_path": str,
        "target_column": str,
        "val_test_size": float,
        "val_size": float,
        "random_state": int,
        "split_strategy": str,
        "target_transform": str,
        "feature_selection": dict,
        "param_grid": dict,
        "rf_param_grid": dict,
        "cv": int,
        "scoring": str,
        "numerical_features": list,
        "nominal_features": list,
        "ordinal_features": list,
        "flat_type_categories": list,
        "passthrough_features": list,
    }
    for key, expected in required_types.items():
        if key not in config:
            raise KeyError(f"config.yaml is missing required key: '{key}'")
        if not isinstance(config[key], expected):
            raise TypeError(
                f"config.yaml key '{key}' must be {expected.__name__}, "
                f"got {type(config[key]).__name__}"
            )

    for split_key in ("val_test_size", "val_size"):
        v = config[split_key]
        if not (0.0 < v < 1.0):
            raise ValueError(
                f"config.yaml key '{split_key}' must be in (0, 1), got {v}"
            )

    if config["cv"] < 2:
        raise ValueError(
            f"config.yaml key 'cv' must be >= 2, got {config['cv']}"
        )

    fs = config["feature_selection"]
    if "method" not in fs:
        raise KeyError("config.yaml is missing 'feature_selection.method'")
    valid_fs_methods = ("none", "variance_threshold", "select_k_best", "select_from_model")
    if fs["method"] not in valid_fs_methods:
        raise ValueError(
            f"config.yaml 'feature_selection.method' must be one of {valid_fs_methods}, "
            f"got '{fs['method']}'"
        )
    if fs["method"] == "variance_threshold":
        if not isinstance(fs.get("variance_threshold"), (int, float)) or fs["variance_threshold"] < 0:
            raise ValueError(
                "config.yaml 'feature_selection.variance_threshold' must be a non-negative number"
            )
    elif fs["method"] == "select_k_best":
        if not isinstance(fs.get("k"), int) or fs["k"] < 1:
            raise ValueError(
                "config.yaml 'feature_selection.k' must be a positive integer"
            )
    elif fs["method"] == "select_from_model":
        if not isinstance(fs.get("lasso_alpha"), (int, float)) or fs["lasso_alpha"] <= 0:
            raise ValueError(
                "config.yaml 'feature_selection.lasso_alpha' must be a positive number"
            )

    valid_transforms = ("none", "log", "log1p", "sqrt")
    if config["target_transform"] not in valid_transforms:
        raise ValueError(
            f"config.yaml key 'target_transform' must be one of {valid_transforms}, "
            f"got '{config['target_transform']}'"
        )

    valid_strategies = ("random", "temporal")
    if config["split_strategy"] not in valid_strategies:
        raise ValueError(
            f"config.yaml key 'split_strategy' must be one of {valid_strategies}, "
            f"got '{config['split_strategy']}'"
        )

    if config["split_strategy"] == "temporal":
        sort_cols = config.get("temporal_sort_columns")
        if not sort_cols or not isinstance(sort_cols, list):
            raise ValueError(
                "config.yaml key 'temporal_sort_columns' must be a non-empty list "
                "when split_strategy is 'temporal'."
            )

    for grid_key in ("param_grid", "rf_param_grid"):
        for param_key, values in config[grid_key].items():
            if "__" not in param_key:
                raise ValueError(
                    f"config.yaml {grid_key} key '{param_key}' must follow the "
                    f"sklearn 'step__parameter' convention (e.g. 'regressor__alpha')"
                )
            if not isinstance(values, list) or len(values) == 0:
                raise ValueError(
                    f"config.yaml {grid_key}['{param_key}'] must be a non-empty list "
                    f"of candidate values, got {type(values).__name__!r}"
                )

    for feature_key in ("numerical_features", "nominal_features", "ordinal_features",
                        "passthrough_features", "flat_type_categories"):
        lst = config[feature_key]
        if len(lst) == 0:
            raise ValueError(f"config.yaml key '{feature_key}' must not be empty")
        if not all(isinstance(item, str) for item in lst):
            raise TypeError(
                f"config.yaml key '{feature_key}' must be a list of strings"
            )

    if "segment_columns" in config:
        if not isinstance(config["segment_columns"], list):
            raise TypeError("config.yaml key 'segment_columns' must be a list")
        if not all(isinstance(c, str) for c in config["segment_columns"]):
            raise TypeError(
                "config.yaml key 'segment_columns' must be a list of strings"
            )


def parse_args(argv=None) -> argparse.Namespace:
    """Parse CLI arguments; accepts an argv list for unit testability."""
    parser = argparse.ArgumentParser(
        description="HDB Resale Price Prediction Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="./src/config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs",
        dest="output_dir",
        help="Directory where all output artifacts are written.",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    _setup_logging(args.output_dir)

    try:
        with open(args.config, "r") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Config file '{args.config}' is not valid YAML: {exc}"
        ) from exc

    validate_config(config)

    # Validate the raw DataFrame before cleaning — cleaning can hide original quality issues
    data_prep = DataPreparation(config)
    df = data_prep.load_data()
    data_prep.validate_data(df)
    cleaned_df = data_prep.clean_data(df)

    selector = data_prep.build_selector()
    model_training = ModelTraining(config, data_prep.preprocessor, selector)

    X_train, X_val, X_test, y_train, y_val, y_test = model_training.split_data(
        cleaned_df
    )

    # Train naive baseline (mean predictor) — sets the performance floor
    naive_models, naive_metrics = model_training.train_naive_baseline(
        X_train, y_train, X_val, y_val
    )

    baseline_models, baseline_metrics = (
        model_training.train_and_evaluate_baseline_models(
            X_train, y_train, X_val, y_val
        )
    )

    tuned_models, tuned_metrics = model_training.train_and_evaluate_tuned_models(
        X_train, y_train, X_val, y_val
    )

    nonlinear_models, nonlinear_metrics = model_training.train_and_evaluate_nonlinear_models(
        X_train, y_train, X_val, y_val
    )

    # Cross-validate every tuned candidate for a robust per-fold comparison
    cv_candidates = {**tuned_models, **nonlinear_models}
    for name, model in cv_candidates.items():
        model_training.cross_validate_model(model, X_train, y_train, name)

    all_models = {**naive_models, **baseline_models, **tuned_models, **nonlinear_models}
    all_metrics = {**naive_metrics, **baseline_metrics, **tuned_metrics, **nonlinear_metrics}

    best_model_name = max(all_metrics, key=lambda k: all_metrics[k]["R²"])
    best_model = all_models[best_model_name]
    logger.info("Best model selected: %s", best_model_name)

    # Retrain the best model on combined train+val before final test evaluation
    best_model_final = model_training.retrain_on_full_training_data(
        best_model, X_train, y_train, X_val, y_val
    )

    model_training.evaluate_final_model(best_model_final, X_test, y_test, best_model_name)

    # Compute test predictions once in original scale — reused by all artifact methods
    y_test_pred = model_training.predict_original_scale(best_model_final, X_test)

    reporter = Reporting(output_dir=args.output_dir)
    reporter.save_model(best_model_final, best_model_name)
    reporter.save_metrics(all_metrics)
    reporter.save_predictions(y_test, y_test_pred)
    reporter.save_residual_analysis(y_test, y_test_pred, best_model_name)
    reporter.save_feature_importances(best_model_final, best_model_name)
    segment_cols = config.get("segment_columns", [])
    if segment_cols:
        reporter.save_segment_errors(X_test, y_test, y_test_pred, segment_cols)
    model_training.persist_selected_features(
        best_model_final,
        str(Path(args.output_dir) / "selected_features.json"),
    )

    regressor = best_model_final.named_steps.get("regressor")
    best_params = regressor.get_params(deep=False) if regressor is not None else {}
    reporter.save_run_config(config, best_model_name, best_params)


if __name__ == "__main__":
    main()