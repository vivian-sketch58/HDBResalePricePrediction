"""
End-to-end smoke test: runs the core pipeline on synthetic data and checks that
all stages complete without error and produce consistent output shapes.

Intentionally avoids GridSearchCV (too slow for a smoke test) — it exercises
DataPreparation, ModelTraining splits, the naive baseline, and Reporting I/O.
"""
import json

import pytest

from src.data_preparation import DataPreparation
from src.model_training import ModelTraining
from src.reporting import Reporting


def test_clean_data_produces_expected_shape(raw_df, base_config):
    cleaned = DataPreparation(base_config).clean_data(raw_df)
    assert len(cleaned) == len(raw_df)
    assert "resale_price" in cleaned.columns
    assert "remaining_lease_months" in cleaned.columns
    assert "year" in cleaned.columns
    assert cleaned.isna().sum().sum() == 0


def test_full_pipeline_no_exceptions(raw_df, base_config, tmp_path):
    """Clean → split → naive baseline → report artifacts — no exceptions raised."""
    data_prep = DataPreparation(base_config)
    cleaned = data_prep.clean_data(raw_df)

    model_training = ModelTraining(base_config, data_prep.preprocessor)
    X_train, X_val, X_test, y_train, y_val, y_test = model_training.split_data(cleaned)

    assert len(X_train) + len(X_val) + len(X_test) == len(cleaned)

    naive_models, naive_metrics = model_training.train_naive_baseline(
        X_train, y_train, X_val, y_val
    )

    assert "naive_mean" in naive_metrics
    assert "R²" in naive_metrics["naive_mean"]
    assert "MAE" in naive_metrics["naive_mean"]
    assert "RMSE" in naive_metrics["naive_mean"]

    y_pred = model_training.predict_original_scale(naive_models["naive_mean"], X_val)
    assert len(y_pred) == len(X_val)

    reporter = Reporting(output_dir=str(tmp_path))
    reporter.save_metrics(naive_metrics)
    reporter.save_predictions(y_val, y_pred)
    reporter.save_residual_analysis(y_val, y_pred, "naive_mean")
    reporter.save_segment_errors(X_val, y_val, y_pred, ["flat_type"])

    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "predictions_test.csv").exists()
    assert (tmp_path / "residual_summary.json").exists()
    assert (tmp_path / "segment_errors_flat_type.csv").exists()


def test_metrics_json_is_valid_after_pipeline(raw_df, base_config, tmp_path):
    data_prep = DataPreparation(base_config)
    cleaned = data_prep.clean_data(raw_df)
    model_training = ModelTraining(base_config, data_prep.preprocessor)
    X_train, X_val, _, y_train, y_val, _ = model_training.split_data(cleaned)
    _, naive_metrics = model_training.train_naive_baseline(X_train, y_train, X_val, y_val)

    reporter = Reporting(output_dir=str(tmp_path))
    reporter.save_metrics(naive_metrics)

    loaded = json.loads((tmp_path / "metrics.json").read_text())
    assert isinstance(loaded["naive_mean"]["R²"], float)
