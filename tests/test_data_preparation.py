import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold

from src.data_preparation import DataPreparation


class TestLoadData:
    def test_missing_file_raises(self, base_config):
        base_config["file_path"] = "nonexistent_file.csv"
        with pytest.raises(FileNotFoundError, match="nonexistent_file.csv"):
            DataPreparation(base_config).load_data()


class TestConvertStoreyRange:
    def test_mid_range(self):
        assert DataPreparation._convert_storey_range("07 TO 09") == 8.0

    def test_low_range(self):
        assert DataPreparation._convert_storey_range("01 TO 03") == 2.0

    def test_high_range(self):
        assert DataPreparation._convert_storey_range("40 TO 42") == 41.0

    def test_same_floor(self):
        assert DataPreparation._convert_storey_range("01 TO 01") == 1.0


class TestExtractLeaseInfo:
    def test_years_and_months(self):
        assert DataPreparation._extract_lease_info("70 years 3 months") == 843

    def test_years_only(self):
        assert DataPreparation._extract_lease_info("85 years") == 1020

    def test_number_only(self):
        assert DataPreparation._extract_lease_info("67") == 804

    def test_singular_year(self):
        assert DataPreparation._extract_lease_info("1 year") == 12

    def test_singular_month(self):
        assert DataPreparation._extract_lease_info("70 years 1 month") == 841

    def test_zero_years(self):
        assert DataPreparation._extract_lease_info("0 years") == 0

    def test_nan_returns_none(self):
        assert DataPreparation._extract_lease_info(float("nan")) is None


class TestBuildSelector:
    def test_none_returns_none(self, base_config):
        base_config["feature_selection"]["method"] = "none"
        assert DataPreparation(base_config).build_selector() is None

    def test_variance_threshold(self, base_config):
        base_config["feature_selection"]["method"] = "variance_threshold"
        sel = DataPreparation(base_config).build_selector()
        assert isinstance(sel, VarianceThreshold)
        assert sel.threshold == base_config["feature_selection"]["variance_threshold"]

    def test_select_k_best(self, base_config):
        base_config["feature_selection"]["method"] = "select_k_best"
        sel = DataPreparation(base_config).build_selector()
        assert isinstance(sel, SelectKBest)

    def test_select_from_model(self, base_config):
        base_config["feature_selection"]["method"] = "select_from_model"
        sel = DataPreparation(base_config).build_selector()
        assert isinstance(sel, SelectFromModel)

    def test_unknown_method_raises(self, base_config):
        base_config["feature_selection"]["method"] = "rfe"
        with pytest.raises(ValueError, match="rfe"):
            DataPreparation(base_config).build_selector()


class TestValidateData:
    def test_valid_df_returns_report(self, raw_df, base_config):
        report = DataPreparation(base_config).validate_data(raw_df)
        assert report["shape"]["rows"] == len(raw_df)
        assert report["shape"]["columns"] == raw_df.shape[1]
        for key in ("missing", "range_violations", "target_summary", "cardinality"):
            assert key in report

    def test_empty_df_raises(self, base_config):
        with pytest.raises(ValueError, match="empty"):
            DataPreparation(base_config).validate_data(pd.DataFrame())

    def test_missing_target_column_raises(self, raw_df, base_config):
        df_no_target = raw_df.drop(columns=["resale_price"])
        with pytest.raises(ValueError, match="resale_price"):
            DataPreparation(base_config).validate_data(df_no_target)

    def test_all_zero_prices_raises(self, raw_df, base_config):
        df_bad = raw_df.copy()
        df_bad["resale_price"] = 0
        with pytest.raises(ValueError, match="zero"):
            DataPreparation(base_config).validate_data(df_bad)

    def test_negative_prices_raises(self, raw_df, base_config):
        df_bad = raw_df.copy()
        df_bad["resale_price"] = -100_000
        with pytest.raises(ValueError, match="negative"):
            DataPreparation(base_config).validate_data(df_bad)


class TestCleanData:
    def test_removes_duplicates(self, raw_df, base_config):
        doubled = pd.concat([raw_df, raw_df.head(5)], ignore_index=True)
        cleaned = DataPreparation(base_config).clean_data(doubled)
        assert len(cleaned) == len(raw_df)

    def test_fixes_four_room(self, base_config):
        row = {
            "id": 1, "town_id": 1, "town_name": "BEDOK",
            "flatm_id": 1, "flatm_name": "Model A",
            "flat_type": "FOUR ROOM", "block": "001", "street_name": "ST",
            "storey_range": "04 TO 06", "floor_area_sqm": 90.0,
            "lease_commence_date": 1990, "remaining_lease": "70 years",
            "month": "2020-01", "resale_price": 400_000,
        }
        cleaned = DataPreparation(base_config).clean_data(pd.DataFrame([row]))
        assert "4 ROOM" in cleaned["flat_type"].values

    def test_drops_expected_columns(self, raw_df, base_config):
        cleaned = DataPreparation(base_config).clean_data(raw_df)
        for col in ("id", "town_id", "flatm_id", "block", "street_name",
                    "remaining_lease", "year_month"):
            assert col not in cleaned.columns

    def test_adds_derived_columns(self, raw_df, base_config):
        cleaned = DataPreparation(base_config).clean_data(raw_df)
        assert "year" in cleaned.columns
        assert "remaining_lease_months" in cleaned.columns

    def test_storey_range_becomes_float(self, raw_df, base_config):
        cleaned = DataPreparation(base_config).clean_data(raw_df)
        assert pd.api.types.is_float_dtype(cleaned["storey_range"])

    def test_does_not_mutate_input(self, raw_df, base_config):
        original_shape = raw_df.shape
        original_cols = list(raw_df.columns)
        DataPreparation(base_config).clean_data(raw_df)
        assert raw_df.shape == original_shape
        assert list(raw_df.columns) == original_cols

    def test_empty_input_raises(self, base_config):
        with pytest.raises(ValueError, match="empty"):
            DataPreparation(base_config).clean_data(pd.DataFrame())


class TestPreprocessor:
    def test_output_has_no_nan(self, cleaned_df, base_config):
        dp = DataPreparation(base_config)
        X = cleaned_df.drop(columns=[base_config["target_column"]])
        out = dp.preprocessor.fit_transform(X)
        arr = out.toarray() if hasattr(out, "toarray") else out
        assert not np.isnan(arr).any()

    def test_output_row_count_matches_input(self, cleaned_df, base_config):
        dp = DataPreparation(base_config)
        X = cleaned_df.drop(columns=[base_config["target_column"]])
        out = dp.preprocessor.fit_transform(X)
        arr = out.toarray() if hasattr(out, "toarray") else out
        assert arr.shape[0] == len(X)

    def test_unknown_nominal_category_does_not_raise(self, cleaned_df, base_config):
        dp = DataPreparation(base_config)
        X = cleaned_df.drop(columns=[base_config["target_column"]])
        dp.preprocessor.fit(X)
        X_new = X.copy()
        X_new["town_name"] = "UNKNOWN_TOWN_XYZ"
        dp.preprocessor.transform(X_new)  # handle_unknown='ignore' — must not raise
