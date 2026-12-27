import numpy as np
import pytest

from src.model_training import ModelTraining, _TRANSFORMS


class TestTransforms:
    @pytest.mark.parametrize("name", ["none", "log", "log1p", "sqrt"])
    def test_round_trip(self, name):
        prices = np.array([200_000.0, 450_000.0, 850_000.0])
        fwd, inv = _TRANSFORMS[name]
        assert np.allclose(inv(fwd(prices)), prices, rtol=1e-9)

    def test_log_increases_with_price(self):
        fwd, _ = _TRANSFORMS["log"]
        assert fwd(500_000.0) > fwd(300_000.0)

    def test_all_expected_keys_present(self):
        assert set(_TRANSFORMS) == {"none", "log", "log1p", "sqrt"}


class TestRandomSplit:
    def test_sizes_add_up(self, cleaned_df, base_config):
        mt = ModelTraining(base_config, None)
        X_train, X_val, X_test, y_train, y_val, y_test = mt.split_data(cleaned_df)
        assert len(X_train) + len(X_val) + len(X_test) == len(cleaned_df)
        assert len(X_train) == len(y_train)
        assert len(X_val) == len(y_val)
        assert len(X_test) == len(y_test)

    def test_no_index_overlap(self, cleaned_df, base_config):
        mt = ModelTraining(base_config, None)
        X_train, X_val, X_test, _, _, _ = mt.split_data(cleaned_df)
        assert set(X_train.index).isdisjoint(X_val.index)
        assert set(X_train.index).isdisjoint(X_test.index)
        assert set(X_val.index).isdisjoint(X_test.index)

    def test_target_excluded_from_features(self, cleaned_df, base_config):
        mt = ModelTraining(base_config, None)
        X_train, _, _, _, _, _ = mt.split_data(cleaned_df)
        assert base_config["target_column"] not in X_train.columns


class TestTemporalSplit:
    def test_sizes_add_up(self, cleaned_df, base_config):
        base_config["split_strategy"] = "temporal"
        base_config["temporal_sort_columns"] = ["year", "month"]
        mt = ModelTraining(base_config, None)
        X_train, X_val, X_test, y_train, y_val, y_test = mt.split_data(cleaned_df)
        assert len(X_train) + len(X_val) + len(X_test) == len(cleaned_df)

    def test_chronological_ordering(self, cleaned_df, base_config):
        base_config["split_strategy"] = "temporal"
        base_config["temporal_sort_columns"] = ["year", "month"]
        mt = ModelTraining(base_config, None)
        X_train, X_val, X_test, _, _, _ = mt.split_data(cleaned_df)

        def to_time(df):
            return df["year"] * 100 + df["month"]

        assert to_time(X_train).max() <= to_time(X_val).min()
        assert to_time(X_val).max() <= to_time(X_test).min()

    def test_missing_sort_column_raises(self, cleaned_df, base_config):
        base_config["split_strategy"] = "temporal"
        base_config["temporal_sort_columns"] = ["nonexistent_col"]
        mt = ModelTraining(base_config, None)
        with pytest.raises(ValueError, match="nonexistent_col"):
            mt.split_data(cleaned_df)
