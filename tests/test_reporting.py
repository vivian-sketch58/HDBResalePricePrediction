import json

import numpy as np
import pandas as pd
import pytest

from src.reporting import Reporting


@pytest.fixture
def reporter(tmp_path):
    return Reporting(output_dir=str(tmp_path))


@pytest.fixture
def prediction_data():
    rng = np.random.default_rng(0)
    n = 60
    y_true = pd.Series(rng.uniform(300_000, 700_000, n), name="resale_price")
    y_pred = y_true.values + rng.normal(0, 20_000, n)
    X = pd.DataFrame({
        "flat_type": rng.choice(["3 ROOM", "4 ROOM", "5 ROOM"], n),
        "town_name": rng.choice(["ANG MO KIO", "BEDOK", "CLEMENTI"], n),
    })
    return X, y_true, y_pred


# --- save_metrics ---

def test_save_metrics_creates_json_file(reporter, tmp_path):
    reporter.save_metrics({"model_a": {"MAE": 10_000.0, "R²": 0.85}})
    assert (tmp_path / "metrics.json").exists()


def test_save_metrics_content_is_valid_json(reporter, tmp_path):
    reporter.save_metrics({"ridge": {"MAE": 15_000.0, "R²": 0.80}})
    loaded = json.loads((tmp_path / "metrics.json").read_text())
    assert loaded["ridge"]["R²"] == pytest.approx(0.80)


# --- save_predictions ---

def test_save_predictions_creates_csv(reporter, tmp_path, prediction_data):
    _, y_true, y_pred = prediction_data
    reporter.save_predictions(y_true, y_pred)
    assert (tmp_path / "predictions_test.csv").exists()


def test_save_predictions_has_expected_columns(reporter, tmp_path, prediction_data):
    _, y_true, y_pred = prediction_data
    reporter.save_predictions(y_true, y_pred)
    df = pd.read_csv(tmp_path / "predictions_test.csv")
    assert set(df.columns) == {"y_true", "y_pred", "residual"}


def test_save_predictions_residual_equals_pred_minus_true(reporter, tmp_path, prediction_data):
    _, y_true, y_pred = prediction_data
    reporter.save_predictions(y_true, y_pred)
    df = pd.read_csv(tmp_path / "predictions_test.csv")
    assert np.allclose(df["residual"], df["y_pred"] - df["y_true"])


def test_save_predictions_row_count(reporter, tmp_path, prediction_data):
    _, y_true, y_pred = prediction_data
    reporter.save_predictions(y_true, y_pred)
    df = pd.read_csv(tmp_path / "predictions_test.csv")
    assert len(df) == len(y_true)


# --- save_residual_analysis ---

def test_save_residual_analysis_creates_json_and_png(reporter, tmp_path, prediction_data):
    _, y_true, y_pred = prediction_data
    reporter.save_residual_analysis(y_true, y_pred, "test_model")
    assert (tmp_path / "residual_summary.json").exists()
    assert (tmp_path / "residual_analysis.png").exists()


def test_save_residual_analysis_summary_has_expected_keys(reporter, tmp_path, prediction_data):
    _, y_true, y_pred = prediction_data
    reporter.save_residual_analysis(y_true, y_pred, "test_model")
    summary = json.loads((tmp_path / "residual_summary.json").read_text())
    for key in ("count", "mean", "std", "min", "max", "skewness", "kurtosis"):
        assert key in summary


# --- save_segment_errors ---

def test_save_segment_errors_creates_csv_and_png(reporter, tmp_path, prediction_data):
    X, y_true, y_pred = prediction_data
    reporter.save_segment_errors(X, y_true, y_pred, ["flat_type"])
    assert (tmp_path / "segment_errors_flat_type.csv").exists()
    assert (tmp_path / "segment_errors_flat_type.png").exists()


def test_save_segment_errors_csv_has_expected_columns(reporter, tmp_path, prediction_data):
    X, y_true, y_pred = prediction_data
    reporter.save_segment_errors(X, y_true, y_pred, ["flat_type"])
    df = pd.read_csv(tmp_path / "segment_errors_flat_type.csv")
    for col in ("flat_type", "count", "mae", "rmse", "median_actual", "mae_pct"):
        assert col in df.columns


def test_save_segment_errors_missing_column_skipped(reporter, tmp_path, prediction_data):
    X, y_true, y_pred = prediction_data
    reporter.save_segment_errors(X, y_true, y_pred, ["nonexistent_column"])
    assert not (tmp_path / "segment_errors_nonexistent_column.csv").exists()


def test_save_segment_errors_multiple_columns(reporter, tmp_path, prediction_data):
    X, y_true, y_pred = prediction_data
    reporter.save_segment_errors(X, y_true, y_pred, ["flat_type", "town_name"])
    assert (tmp_path / "segment_errors_flat_type.csv").exists()
    assert (tmp_path / "segment_errors_town_name.csv").exists()
