import copy

import pytest

from main import validate_config

# A complete valid config — individual tests mutate a copy of this.
_VALID = {
    "file_path": "data.csv",
    "target_column": "resale_price",
    "val_test_size": 0.2,
    "val_size": 0.5,
    "random_state": 42,
    "split_strategy": "random",
    "target_transform": "none",
    "feature_selection": {
        "method": "none",
        "variance_threshold": 0.01,
        "k": 5,
        "lasso_alpha": 0.001,
    },
    "param_grid": {"regressor__alpha": [0.1], "regressor__fit_intercept": [True]},
    "rf_param_grid": {"regressor__n_estimators": [10], "regressor__max_depth": [5], "regressor__min_samples_leaf": [1]},
    "cv": 2,
    "scoring": "r2",
    "numerical_features": ["floor_area_sqm", "remaining_lease_months", "lease_commence_date", "year"],
    "nominal_features": ["month", "town_name", "flatm_name"],
    "ordinal_features": ["flat_type"],
    "flat_type_categories": ["1 ROOM", "2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "MULTI-GENERATION", "EXECUTIVE"],
    "passthrough_features": ["storey_range"],
}


@pytest.fixture
def valid_config():
    return copy.deepcopy(_VALID)


def test_valid_config_passes(valid_config):
    validate_config(valid_config)  # must not raise


def test_missing_key_raises(valid_config):
    del valid_config["target_column"]
    with pytest.raises(KeyError, match="target_column"):
        validate_config(valid_config)


def test_wrong_type_int_as_string_raises(valid_config):
    valid_config["cv"] = "5"
    with pytest.raises(TypeError, match="cv"):
        validate_config(valid_config)


def test_val_test_size_too_large_raises(valid_config):
    valid_config["val_test_size"] = 1.5
    with pytest.raises(ValueError, match="val_test_size"):
        validate_config(valid_config)


def test_val_test_size_zero_raises(valid_config):
    valid_config["val_test_size"] = 0.0
    with pytest.raises(ValueError, match="val_test_size"):
        validate_config(valid_config)


def test_cv_too_small_raises(valid_config):
    valid_config["cv"] = 1
    with pytest.raises(ValueError, match="cv"):
        validate_config(valid_config)


def test_bad_split_strategy_raises(valid_config):
    valid_config["split_strategy"] = "kfold"
    with pytest.raises(ValueError, match="split_strategy"):
        validate_config(valid_config)


def test_bad_target_transform_raises(valid_config):
    valid_config["target_transform"] = "boxcox"
    with pytest.raises(ValueError, match="target_transform"):
        validate_config(valid_config)


def test_param_grid_key_missing_step_prefix_raises(valid_config):
    valid_config["param_grid"] = {"alpha": [0.1]}
    with pytest.raises(ValueError, match="param_grid"):
        validate_config(valid_config)


def test_temporal_strategy_without_sort_columns_raises(valid_config):
    valid_config["split_strategy"] = "temporal"
    # temporal_sort_columns not present
    with pytest.raises(ValueError, match="temporal_sort_columns"):
        validate_config(valid_config)


def test_bad_feature_selection_method_raises(valid_config):
    valid_config["feature_selection"]["method"] = "rfe"
    with pytest.raises(ValueError, match="feature_selection.method"):
        validate_config(valid_config)


def test_temporal_strategy_with_sort_columns_passes(valid_config):
    valid_config["split_strategy"] = "temporal"
    valid_config["temporal_sort_columns"] = ["year", "month"]
    validate_config(valid_config)  # must not raise


def test_param_grid_value_not_a_list_raises(valid_config):
    valid_config["param_grid"]["regressor__alpha"] = 0.1
    with pytest.raises(ValueError, match="non-empty list"):
        validate_config(valid_config)


def test_param_grid_value_empty_list_raises(valid_config):
    valid_config["param_grid"]["regressor__alpha"] = []
    with pytest.raises(ValueError, match="non-empty list"):
        validate_config(valid_config)


def test_feature_list_empty_raises(valid_config):
    valid_config["numerical_features"] = []
    with pytest.raises(ValueError, match="numerical_features"):
        validate_config(valid_config)


def test_feature_selection_variance_threshold_negative_raises(valid_config):
    valid_config["feature_selection"]["method"] = "variance_threshold"
    valid_config["feature_selection"]["variance_threshold"] = -1.0
    with pytest.raises(ValueError, match="variance_threshold"):
        validate_config(valid_config)


def test_feature_selection_k_zero_raises(valid_config):
    valid_config["feature_selection"]["method"] = "select_k_best"
    valid_config["feature_selection"]["k"] = 0
    with pytest.raises(ValueError, match=r"feature_selection\.k"):
        validate_config(valid_config)


def test_feature_selection_lasso_alpha_zero_raises(valid_config):
    valid_config["feature_selection"]["method"] = "select_from_model"
    valid_config["feature_selection"]["lasso_alpha"] = 0.0
    with pytest.raises(ValueError, match="lasso_alpha"):
        validate_config(valid_config)


def test_segment_columns_not_a_list_raises(valid_config):
    valid_config["segment_columns"] = "flat_type"
    with pytest.raises(TypeError, match="segment_columns"):
        validate_config(valid_config)
