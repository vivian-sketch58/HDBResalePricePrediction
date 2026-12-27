# Standard library imports
import logging
from typing import Any, Dict

# Third-party imports
import yaml
from sklearn.utils._testing import ignore_warnings

# Local application/library specific imports
from src.data_preparation import DataPreparation
from src.model_training import ModelTraining

logging.basicConfig(level=logging.INFO)


def validate_config(config: Dict[str, Any]) -> None:
    """Raise a descriptive error if the config is missing keys or has wrong types."""
    required_types = {
        "file_path": str,
        "target_column": str,
        "val_test_size": float,
        "val_size": float,
        "param_grid": dict,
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

    for param_key in config["param_grid"]:
        if "__" not in param_key:
            raise ValueError(
                f"config.yaml param_grid key '{param_key}' must follow the "
                f"sklearn 'step__parameter' convention (e.g. 'regressor__alpha')"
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


@ignore_warnings(category=Warning)
def main():

    # Configuration file path
    config_path = "./src/config.yaml"

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    validate_config(config)

    # Initialize data preparation, load raw data, and validate before cleaning
    data_prep = DataPreparation(config)
    df = data_prep.load_data()
    data_prep.validate_data(df)
    cleaned_df = data_prep.clean_data(df)

    # Initialize model training with the created preprocessor
    model_training = ModelTraining(config, data_prep.preprocessor)

    # Split the data
    X_train, X_val, X_test, y_train, y_val, y_test = model_training.split_data(
        cleaned_df
    )


    # Train and evaluate baseline models with default hyperparameters
    baseline_models, baseline_metrics = (
        model_training.train_and_evaluate_baseline_models(
            X_train, y_train, X_val, y_val
        )
    )

    # Train and evaluate tuned models with hyperparameter tuning
    tuned_models, tuned_metrics = model_training.train_and_evaluate_tuned_models(
        X_train, y_train, X_val, y_val
    )

    # Combine all models and their metrics into dictionaries
    all_models = {**baseline_models, **tuned_models}
    all_metrics = {**baseline_metrics, **tuned_metrics}

    # Find the best model based on R² score
    best_model_name = max(all_metrics, key=lambda k: all_metrics[k]["R²"])
    best_model = all_models[best_model_name]
    logging.info(f"Best Model Found: {best_model_name}")

    # Evaluate the best model on the test set
    model_training.evaluate_final_model(best_model, X_test, y_test, best_model_name)


if __name__ == "__main__":  # refer to run this code only when this file is executed directly
    main()