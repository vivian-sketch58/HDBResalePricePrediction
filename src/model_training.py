# Standard library imports
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

# Related third-party imports
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error, 
    mean_squared_error, 
    root_mean_squared_error, 
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline

_TRANSFORMS: Dict[str, Tuple[Callable, Callable]] = {
    "none":  (lambda y: y,    lambda y: y),
    "log":   (np.log,         np.exp),
    "log1p": (np.log1p,       np.expm1),
    "sqrt":  (np.sqrt,        np.square),
}


class ModelTraining:
    """
    A class used to train and evaluate machine learning models on HDB resale prices data.

    Attributes:
    -----------
    config : Dict[str, Any]
        Configuration dictionary containing parameters for model training and evaluation.
    preprocessor : sklearn.compose.ColumnTransformer
        A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        preprocessor: ColumnTransformer,
        selector: Optional[Any] = None,
    ):
        """
        Initialize the ModelTraining class with configuration and preprocessor.

        Args:
        -----
        config (Dict[str, Any]): Configuration dictionary containing parameters for model training and evaluation.
        preprocessor (sklearn.compose.ColumnTransformer): A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
        selector (optional): An unfitted sklearn feature selector (e.g. VarianceThreshold,
            SelectKBest, SelectFromModel). Pass None to skip feature selection.
        """
        self.config = config
        self.preprocessor = preprocessor
        self.selector = selector
        transform_name = config.get("target_transform", "none")
        self._transform, self._inverse = _TRANSFORMS[transform_name]
        logging.info("Target transform: %s", transform_name)
        logging.info(
            "Feature selector: %s",
            type(selector).__name__ if selector is not None else "none",
        )

    def _build_pipeline(self, model) -> Pipeline:
        """Return a fresh Pipeline for one model, cloning the selector if present."""
        steps = [("preprocessor", self.preprocessor)]
        if self.selector is not None:
            steps.append(("selector", clone(self.selector)))
        steps.append(("regressor", model))
        return Pipeline(steps=steps)

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
    ]:
        """
        Split the data into training, validation, and test sets.

        Dispatches to _random_split or _temporal_split based on
        config['split_strategy'].

        Args:
        -----
        df (pd.DataFrame): The cleaned DataFrame from DataPreparation.

        Returns:
        --------
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test).
        """
        logging.info("Starting data splitting (strategy: %s).", self.config["split_strategy"])
        strategy = self.config["split_strategy"]
        if strategy == "temporal":
            result = self._temporal_split(df)
        else:
            result = self._random_split(df)
        logging.info("Data split into train, validation, and test sets.")
        return result

    def _random_split(
        self, df: pd.DataFrame
    ) -> Tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
    ]:
        """
        Stratify-free random split using train_test_split.

        Uses config keys: target_column, val_test_size, val_size, random_state.
        """
        random_state = self.config["random_state"]
        X = df.drop(columns=self.config["target_column"])
        y = df[self.config["target_column"]]
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=self.config["val_test_size"], random_state=random_state
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=self.config["val_size"], random_state=random_state
        )
        logging.info(
            "Random split: train=%d  val=%d  test=%d",
            len(X_train), len(X_val), len(X_test),
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    def _temporal_split(
        self, df: pd.DataFrame
    ) -> Tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
    ]:
        """
        Chronological split: sort by temporal_sort_columns, then slice.

        Uses config keys: target_column, val_test_size, val_size,
        temporal_sort_columns. No shuffling — preserves time ordering so
        validation and test sets are strictly newer than training data.
        """
        sort_cols = self.config.get("temporal_sort_columns", ["year", "month"])
        missing = [c for c in sort_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"temporal_sort_columns refers to columns not in the DataFrame: {missing}"
            )
        df_sorted = df.sort_values(sort_cols).reset_index(drop=True)
        n = len(df_sorted)
        n_temp = round(n * self.config["val_test_size"])
        n_test = round(n_temp * self.config["val_size"])

        train_df = df_sorted.iloc[: n - n_temp]
        val_df   = df_sorted.iloc[n - n_temp : n - n_test]
        test_df  = df_sorted.iloc[n - n_test :]

        target_col = self.config["target_column"]
        X_train, y_train = train_df.drop(columns=target_col), train_df[target_col]
        X_val,   y_val   = val_df.drop(columns=target_col),   val_df[target_col]
        X_test,  y_test  = test_df.drop(columns=target_col),  test_df[target_col]

        logging.info(
            "Temporal split (sorted by %s): train=%d  val=%d  test=%d",
            sort_cols, len(X_train), len(X_val), len(X_test),
        )
        return X_train, X_val, X_test, y_train, y_val, y_test



    def cross_validate_model(
        self,
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        model_name: str,
    ) -> Dict[str, Any]:
        """
        Run K-fold cross-validation and return per-fold metrics and summary statistics.

        Uses TimeSeriesSplit when split_strategy is 'temporal' (preserving time order
        inside the training window), and shuffled KFold otherwise.

        All metrics are reported in the original target scale: predictions are
        inverse-transformed before MAE, RMSE, and R² are computed, so results
        are directly comparable across models with different target_transform settings.

        Args:
        -----
        pipeline (Pipeline): A fitted or unfitted pipeline — it is cloned fresh
            for every fold, so fitting state is never shared across folds.
        X_train (pd.DataFrame): Full training features.
        y_train (pd.Series): Full training target in original (untransformed) scale.
        model_name (str): Label used in log output.

        Returns:
        --------
        Dict with keys 'fold_metrics' (list of per-fold dicts) and 'summary'
            (mean ± std for each metric).
        """
        n_splits = self.config["cv"]
        if self.config["split_strategy"] == "temporal":
            splitter = TimeSeriesSplit(n_splits=n_splits)
        else:
            splitter = KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=self.config["random_state"],
            )

        fold_results = []
        for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_train), start=1):
            X_f_tr = X_train.iloc[train_idx]
            y_f_tr = y_train.iloc[train_idx]
            X_f_val = X_train.iloc[val_idx]
            y_f_val = y_train.iloc[val_idx]

            fold_pipeline = clone(pipeline)
            fold_pipeline.fit(X_f_tr, self._transform(y_f_tr))
            y_pred = self._inverse(fold_pipeline.predict(X_f_val))

            fold_results.append({
                "fold": fold_idx,
                "MAE":  float(mean_absolute_error(y_f_val, y_pred)),
                "RMSE": float(root_mean_squared_error(y_f_val, y_pred)),
                "R²":   float(r2_score(y_f_val, y_pred)),
            })

        metrics = ("MAE", "RMSE", "R²")
        summary = {
            m: {
                "mean": round(float(np.mean([r[m] for r in fold_results])), 4),
                "std":  round(float(np.std( [r[m] for r in fold_results])), 4),
            }
            for m in metrics
        }

        splitter_name = type(splitter).__name__
        logging.info("=== CV Summary: %s (%s, %d folds) ===", model_name, splitter_name, n_splits)
        logging.info("%-6s  %12s  %12s  %8s", "Fold", "MAE", "RMSE", "R²")
        for r in fold_results:
            logging.info("%-6d  %12,.0f  %12,.0f  %8.4f", r["fold"], r["MAE"], r["RMSE"], r["R²"])
        logging.info("%-6s  %12s  %12s  %8s", "------", "------------", "------------", "--------")
        logging.info(
            "%-6s  %9,.0f±%-4.0f  %9,.0f±%-4.0f  %6.4f±%.4f",
            "mean",
            summary["MAE"]["mean"],  summary["MAE"]["std"],
            summary["RMSE"]["mean"], summary["RMSE"]["std"],
            summary["R²"]["mean"],   summary["R²"]["std"],
        )
        logging.info("=== End CV Summary: %s ===", model_name)

        return {"fold_metrics": fold_results, "summary": summary}

    def train_naive_baseline(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Train a DummyRegressor that always predicts the mean of the training
        target. This sets the performance floor: any model that cannot beat
        this baseline is not adding value over a trivial predictor.

        The pipeline has no preprocessor or selector because DummyRegressor
        ignores X entirely.

        Args:
        -----
        X_train, y_train, X_val, y_val: same convention as the other train methods.

        Returns:
        --------
        Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]: pipelines and
            metrics under the key 'naive_mean'.
        """
        logging.info("Training naive baseline (mean predictor).")
        pipeline = Pipeline([("regressor", DummyRegressor(strategy="mean"))])
        pipeline.fit(X_train, self._transform(y_train))
        metrics = self._evaluate_model(pipeline, X_val, y_val, "naive_mean")
        return {"naive_mean": pipeline}, {"naive_mean": metrics}

    def train_and_evaluate_baseline_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Create, train, and evaluate baseline models.

        Args:
        -----
        X_train (pd.DataFrame): The training features.
        y_train (pd.Series): The training target variable.
        X_val (pd.DataFrame): The validation features.
        y_val (pd.Series): The validation target variable.

        Returns:
        --------
        Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]: A tuple containing the trained pipelines and their evaluation metrics.
        """
        logging.info("Training and evaluating baseline models.")
        models = {
            "linear_regression": LinearRegression(),
            "ridge": Ridge(),
            "lasso": Lasso(),
        }
        pipelines = {}
        metrics = {}

        for model_name, model in models.items():
            pipeline = self._build_pipeline(model)
            pipeline.fit(X_train, self._transform(y_train))
            pipelines[model_name] = pipeline
            metrics[model_name] = self._evaluate_model(
                pipeline, X_val, y_val, model_name
            )

        return pipelines, metrics


    def train_and_evaluate_tuned_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Perform hyperparameter tuning for Ridge and Lasso models and evaluate them.

        Args:
        -----
        X_train (pd.DataFrame): The training features.
        y_train (pd.Series): The training target variable.
        X_val (pd.DataFrame): The validation features.
        y_val (pd.Series): The validation target variable.

        Returns:
        --------
        Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]: A tuple containing the tuned pipelines and their evaluation metrics.
        """
        logging.info("Starting hyperparameter tuning.")
        tuned_models = {}
        tuned_metrics = {}
        param_grid = self.config["param_grid"] # uses parameters like 'param_grid', 'cv', and 'scoring' from the configuration file for hyperparameter tuning.
        cv = self.config["cv"]
        scoring = self.config["scoring"]

        models = {"ridge_tuned": Ridge(), "lasso_tuned": Lasso()}

        for model_name, model in models.items():
            # Create the pipeline with a (Lasso/Ridge/Linear Regression) model
            pipeline = self._build_pipeline(model)
            # Perform grid search with cross-validation for models (Lasso/ Ridge regression)
            grid_search = GridSearchCV(
                pipeline, param_grid, cv=cv, scoring=scoring, n_jobs=-1
            )
            # Fit the pipeline to the training data
            grid_search.fit(X_train, self._transform(y_train))
            # Evaluate the best model on the validation set
            tuned_models[model_name] = grid_search.best_estimator_
            # Calculate metrics for validation set
            tuned_metrics[model_name] = self._evaluate_model(
                tuned_models[model_name], X_val, y_val, model_name + " (tuned)"
            )

        logging.info("Hyperparameter tuning completed.")
        return tuned_models, tuned_metrics


    def evaluate_final_model(
        self, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, model_name: str
    ) -> Dict[str, float]:
        """
        Evaluate the final model on the test set and log the metrics.

        Args:
        -----
        model (Pipeline): The trained model pipeline.
        X_test (pd.DataFrame): The test features.
        y_test (pd.Series): The test target variable.
        model_name (str): The name of the model being evaluated.

        Returns:
        --------
        Dict[str, float]: A dictionary containing the evaluation metrics.
        """
        # Predict on the test set with model and invert any target transform
        y_test_pred = self._inverse(model.predict(X_test))
        # Calculate metrics for the test set for model
        metrics = {
            "MAE": mean_absolute_error(y_test, y_test_pred),
            "MSE": mean_squared_error(y_test, y_test_pred),
            "RMSE": root_mean_squared_error(y_test, y_test_pred),
            "R²": r2_score(y_test, y_test_pred),
        }
        logging.info(f"Final Test Metrics for {model_name}:")
        for metric_name, metric_value in metrics.items():
            logging.info(f"{metric_name}: {metric_value}")
        return metrics


    def train_and_evaluate_nonlinear_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Tune and evaluate non-linear models via GridSearchCV.

        Currently trains one model family: Random Forest. The same preprocessor
        and selector pipeline used for linear models is reused — scaling is
        neutral for trees, and OHE columns are equivalent to indicator splits.

        Args:
        -----
        X_train, y_train, X_val, y_val: same convention as other train methods.

        Returns:
        --------
        Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]: tuned pipelines
            and validation metrics.
        """
        logging.info("Starting non-linear model training.")
        tuned_models: Dict[str, Pipeline] = {}
        tuned_metrics: Dict[str, Dict[str, float]] = {}

        rf = RandomForestRegressor(
            random_state=self.config["random_state"],
            n_jobs=1,
        )
        pipeline = self._build_pipeline(rf)
        grid_search = GridSearchCV(
            pipeline,
            self.config["rf_param_grid"],
            cv=self.config["cv"],
            scoring=self.config["scoring"],
            n_jobs=-1,
        )
        grid_search.fit(X_train, self._transform(y_train))
        logging.info("Random Forest best params: %s", grid_search.best_params_)
        tuned_models["random_forest_tuned"] = grid_search.best_estimator_
        tuned_metrics["random_forest_tuned"] = self._evaluate_model(
            grid_search.best_estimator_, X_val, y_val, "random_forest_tuned"
        )

        logging.info("Non-linear model training completed.")
        return tuned_models, tuned_metrics

    def predict_original_scale(
        self, pipeline: Pipeline, X: pd.DataFrame
    ) -> np.ndarray:
        """Predict and inverse-transform so the result is in original target units."""
        return self._inverse(pipeline.predict(X))

    def retrain_on_full_training_data(
        self,
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Pipeline:
        """
        Retrain the best model's pipeline on the combined train + validation data.

        Model selection (hyperparameter search and best-model comparison) was
        performed using X_train / X_val. Before final test evaluation, those
        held-out validation rows should be returned to the training pool so the
        deployed model has seen all non-test information.

        The pipeline is cloned before fitting so the validated best-estimator
        object is not mutated, keeping the validation-set metrics intact for
        logging and audit.

        Args:
        -----
        pipeline (Pipeline): The best fitted pipeline from model selection.
        X_train, y_train: Original training features and target.
        X_val, y_val: Validation features and target.

        Returns:
        --------
        Pipeline: A fresh pipeline with identical hyperparameters, fitted on
            the full train + validation set.
        """
        X_full = pd.concat([X_train, X_val], ignore_index=True)
        y_full = pd.concat([y_train, y_val], ignore_index=True)

        retrained = clone(pipeline)
        retrained.fit(X_full, self._transform(y_full))

        logging.info(
            "Best model retrained on combined train+val data: %d rows "
            "(train=%d, val=%d).",
            len(X_full), len(X_train), len(X_val),
        )
        return retrained

    def persist_selected_features(self, pipeline: Pipeline, output_path: str) -> None:
        """
        Extract the final selected feature list from a fitted pipeline and save it to JSON.

        When no selector step is present every preprocessed feature is included.
        The names are taken from the preprocessor's get_feature_names_out(), so
        they carry the step prefix (e.g. 'num__floor_area_sqm', 'nom__town_name_...').

        Args:
        -----
        pipeline (Pipeline): A fitted sklearn Pipeline containing at least a
            'preprocessor' step and optionally a 'selector' step.
        output_path (str): Destination path for the JSON file.
        """
        if "preprocessor" not in pipeline.named_steps:
            logging.warning(
                "Pipeline has no 'preprocessor' step (e.g. naive baseline) "
                "— feature list not persisted."
            )
            return

        all_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())

        if "selector" in pipeline.named_steps:
            mask = pipeline.named_steps["selector"].get_support()
            selected = [n for n, keep in zip(all_names, mask) if keep]
        else:
            selected = all_names

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(selected, f, indent=2)

        logging.info(
            "Selected %d / %d features — persisted to '%s'",
            len(selected), len(all_names), out,
        )

    def _evaluate_model(
        self, model: Pipeline, X_val: pd.DataFrame, y_val: pd.Series, model_name: str
    ) -> Dict[str, float]:
        """
        Evaluate a model on the validation set and log the metrics.

        Args:
        -----
        model (Pipeline): The trained model pipeline.
        X_val (pd.DataFrame): The validation features.
        y_val (pd.Series): The validation target variable.
        model_name (str): The name of the model being evaluated.

        Returns:
        --------
        Dict[str, float]: A dictionary containing the evaluation metrics.
        """
        # Predict on the validation set with model and invert any target transform
        y_val_pred = self._inverse(model.predict(X_val))
        # Calculate metrics for validation set
        metrics = {
            "MAE": mean_absolute_error(y_val, y_val_pred),
            "MSE": mean_squared_error(y_val, y_val_pred),
            "RMSE": root_mean_squared_error(y_val, y_val_pred),
            "R²": r2_score(y_val, y_val_pred),
        }
        logging.info(f"{model_name} Validation Metrics:")
        for metric_name, metric_value in metrics.items():
            logging.info(f"{metric_name}: {metric_value}")
        return metrics






