import copy

import numpy as np
import pandas as pd
import pytest

_BASE_CONFIG = {
    "file_path": "dummy.csv",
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
    "param_grid": {
        "regressor__alpha": [0.1],
        "regressor__fit_intercept": [True],
    },
    "rf_param_grid": {
        "regressor__n_estimators": [10],
        "regressor__max_depth": [5],
        "regressor__min_samples_leaf": [1],
    },
    "cv": 2,
    "scoring": "r2",
    "numerical_features": ["floor_area_sqm", "remaining_lease_months", "lease_commence_date", "year"],
    "nominal_features": ["month", "town_name", "flatm_name"],
    "ordinal_features": ["flat_type"],
    "flat_type_categories": ["1 ROOM", "2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "MULTI-GENERATION", "EXECUTIVE"],
    "passthrough_features": ["storey_range"],
}


@pytest.fixture
def base_config():
    return copy.deepcopy(_BASE_CONFIG)


@pytest.fixture
def raw_df():
    """Minimal synthetic raw DataFrame matching the HDB CSV schema (120 rows)."""
    rng = np.random.default_rng(42)
    n = 120
    towns = ["ANG MO KIO", "BEDOK", "CLEMENTI", "JURONG WEST", "TAMPINES"]
    flat_models = ["Model A", "Improved", "New Generation"]
    return pd.DataFrame({
        "id": range(n),
        "town_id": rng.integers(1, 6, n),
        "town_name": rng.choice(towns, n),
        "flatm_id": rng.integers(1, 4, n),
        "flatm_name": rng.choice(flat_models, n),
        "flat_type": rng.choice(["3 ROOM", "4 ROOM", "5 ROOM"], n),
        "block": [f"{i:03d}" for i in range(n)],
        "street_name": [f"Street {i}" for i in range(n)],
        "storey_range": rng.choice(["01 TO 03", "04 TO 06", "07 TO 09", "10 TO 12"], n),
        "floor_area_sqm": rng.uniform(60.0, 150.0, n).round(1),
        "lease_commence_date": rng.integers(1975, 2000, n).tolist(),
        "remaining_lease": [f"{y} years" for y in rng.integers(60, 90, n)],
        "month": [
            f"{y}-{m:02d}"
            for y, m in zip(rng.integers(2017, 2024, n), rng.integers(1, 13, n))
        ],
        "resale_price": rng.uniform(250_000, 750_000, n).round(-3),
    })


@pytest.fixture
def cleaned_df(raw_df, base_config):
    from src.data_preparation import DataPreparation
    return DataPreparation(base_config).clean_data(raw_df)
