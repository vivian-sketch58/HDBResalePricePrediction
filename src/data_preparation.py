"""Data loading, validation, cleaning, and preprocessing for the HDB pipeline."""
# Standard library imports
import logging
import re
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Related third-party imports
import pandas as pd 
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_regression
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

class DataPreparation:
    """Clean and preprocess the HDB resale prices dataset.

    Builds and holds the ColumnTransformer preprocessor so it can be shared
    with ModelTraining without rebuilding it.

    Attributes:
        config (Dict[str, Any]): Configuration dict loaded from config.yaml.
        preprocessor (ColumnTransformer): Encoding/scaling pipeline built from config.
    """

    def __init__(self, config: Dict[str, Any]):
        """Build the preprocessor from config."""
        self.config = config
        self.preprocessor = self._create_preprocessor()

    def load_data(self) -> pd.DataFrame:
        """
        Load the raw dataset from the path specified in config.

        Returns:
            pd.DataFrame: The raw, unprocessed DataFrame.

        Raises:
            FileNotFoundError: If the file at config['file_path'] does not exist.
        """
        file_path = Path(self.config["file_path"])
        if not file_path.exists():
            raise FileNotFoundError(
                f"Data file not found: '{file_path}'. "
                f"Check 'file_path' in config.yaml."
            )
        df = pd.read_csv(file_path)
        logger.info(f"Loaded '{file_path}': {df.shape[0]:,} rows, {df.shape[1]} columns.")
        logger.info("Column dtypes:\n%s", df.dtypes.to_string())
        return df

    def build_selector(self):
        """
        Return an unfitted sklearn feature selector based on config, or None.

        The selector is added as a Pipeline step between the preprocessor and
        the regressor, so it operates on the already-encoded numeric matrix.

        Returns:
            An unfitted sklearn selector, or None when method is 'none'.
        """
        fs = self.config.get("feature_selection", {})
        method = fs.get("method", "none")

        if method == "none":
            return None
        if method == "variance_threshold":
            return VarianceThreshold(threshold=fs["variance_threshold"])
        if method == "select_k_best":
            return SelectKBest(f_regression, k=fs["k"])
        if method == "select_from_model":
            return SelectFromModel(Lasso(alpha=fs["lasso_alpha"], max_iter=10_000))
        raise ValueError(f"Unknown feature_selection method: '{method}'")

    def validate_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Produce a structured validation report on the raw DataFrame.

        Covers: missing values, impossible numeric ranges, target sanity,
        and categorical cardinality. Logs a human-readable summary and raises
        ValueError if any critical violation is found (e.g. target is all zeros).

        Args:
            df (pd.DataFrame): The raw DataFrame returned by load_data().

        Returns:
            Dict[str, Any]: Validation report with keys 'shape', 'missing',
                'range_violations', 'target_summary', and 'cardinality'.
        """
        if df.empty:
            raise ValueError(
                "Input DataFrame is empty — no data to validate or process."
            )

        target_col = self.config["target_column"]
        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found in DataFrame. "
                f"Available columns: {sorted(df.columns.tolist())}"
            )

        report: Dict[str, Any] = {}
        critical: list = []

        # 1. Shape
        report["shape"] = {"rows": len(df), "columns": df.shape[1]}

        # 2. Missing values — only columns that have at least one NaN
        missing = {}
        for col in df.columns:
            n = int(df[col].isna().sum())
            if n > 0:
                missing[col] = {"count": n, "pct": round(n / len(df) * 100, 2)}
        report["missing"] = missing

        # 3. Domain-specific range violations on raw numeric columns
        range_checks = [
            ("resale_price",        lambda s: s <= 0,    "resale_price <= 0"),
            ("floor_area_sqm",      lambda s: s <= 0,    "floor_area_sqm <= 0"),
            ("lease_commence_date", lambda s: s < 1960,  "lease_commence_date < 1960"),
            ("lease_commence_date", lambda s: s > 2030,  "lease_commence_date > 2030"),
        ]
        violations = []
        for col, condition, label in range_checks:
            if col not in df.columns:
                continue
            n = int(condition(df[col]).sum())
            if n > 0:
                violations.append({
                    "column": col,
                    "condition": label,
                    "count": n,
                    "pct": round(n / len(df) * 100, 4),
                })
        report["range_violations"] = violations

        # 4. Target sanity (target_col presence is guaranteed by the check above)
        tgt = df[target_col].dropna()
        zeros = int((tgt == 0).sum())
        negatives = int((tgt < 0).sum())
        report["target_summary"] = {
            "count": len(tgt),
            "min": float(tgt.min()),
            "max": float(tgt.max()),
            "mean": round(float(tgt.mean()), 2),
            "median": float(tgt.median()),
            "zeros": zeros,
            "negatives": negatives,
        }
        if zeros + negatives > 0:
            critical.append(
                f"Target '{target_col}' contains {zeros} zero(s) "
                f"and {negatives} negative(s)."
            )

        # 5. Categorical cardinality (object columns only)
        cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
        report["cardinality"] = {
            col: int(df[col].nunique(dropna=True)) for col in cat_cols
        }

        # --- Log human-readable summary ---
        logger.info("=== Data Validation Report ===")
        logger.info("Shape: %d rows, %d columns", report["shape"]["rows"], report["shape"]["columns"])

        if report["missing"]:
            logger.warning("Missing values detected:")
            for col, stats in report["missing"].items():
                logger.warning("  %-30s %6d missing  (%5.2f%%)", col, stats["count"], stats["pct"])
        else:
            logger.info("Missing values: none")

        if report["range_violations"]:
            logger.warning("Range violations:")
            for v in report["range_violations"]:
                logger.warning("  %-40s %6d rows (%s%%)", v["condition"], v["count"], v["pct"])
        else:
            logger.info("Range violations: none")

        ts = report["target_summary"]
        logger.info(
            "Target '%s': min=%.0f  max=%.0f  mean=%.0f  median=%.0f  "
            "zeros=%d  negatives=%d",
            target_col, ts["min"], ts["max"], ts["mean"], ts["median"],
            ts["zeros"], ts["negatives"],
        )

        logger.info("Categorical cardinality:")
        for col, n_unique in report["cardinality"].items():
            logger.info("  %-30s %d unique values", col, n_unique)

        logger.info("=== End Validation Report ===")

        if critical:
            raise ValueError(
                "Critical data quality issues found:\n"
                + "\n".join(f"  - {msg}" for msg in critical)
            )

        return report

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean the raw DataFrame and derive features needed by the pipeline.

        Operates on a copy of df to avoid mutating the caller's object.
        The order of steps matters: duplicates and value fixes happen first
        so downstream transformations work on consistent data.

        Args:
            df (pd.DataFrame): Raw DataFrame from load_data().

        Returns:
            pd.DataFrame: Cleaned DataFrame with derived columns added and
                surrogate-key/free-text columns dropped.
        """
        df = df.copy()
        logger.info("Starting data cleaning.")

        df = df.drop_duplicates()
        if df.empty:
            raise ValueError(
                "DataFrame is empty after removing duplicates — no data to clean."
            )

        # Source inconsistency: some early records use 'FOUR ROOM' instead of the standard '4 ROOM'
        df['flat_type'] = df['flat_type'].replace('FOUR ROOM', '4 ROOM')

        # A handful of rows have negative lease_commence_date due to data-entry errors
        df['lease_commence_date'] = df['lease_commence_date'].abs()

        df['storey_range'] = df['storey_range'].apply(self._convert_storey_range)

        df = self._fill_missing_names(df, 'town_id', 'town_name')
        df = self._fill_missing_names(df, 'flatm_id', 'flatm_name')

        # id/town_id/flatm_id are surrogate keys; name columns carry the same information
        df = df.drop(columns=['id', 'town_id', 'flatm_id'])

        # Decompose the 'YYYY-MM' month string into separate numeric year and month features
        df['year_month'] = pd.to_datetime(df['month'], format='%Y-%m')
        df['year'] = df['year_month'].dt.year
        df['month'] = df['year_month'].dt.month
        df = df.drop(columns=['year_month'])

        df['remaining_lease_months'] = df['remaining_lease'].apply(self._extract_lease_info)

        # remaining_lease replaced by remaining_lease_months; block/street_name have too-high
        # cardinality to encode and don't add signal beyond town_name
        df = df.drop(columns=['remaining_lease', 'block', 'street_name'])

        logger.info("Data cleaning completed.")
        return df
    
    def _create_preprocessor(self) -> ColumnTransformer:
        """Build the ColumnTransformer used by every model pipeline."""
        numerical_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])

        nominal_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        ordinal_transformer = Pipeline(steps=[
            ('ordinal',
             OrdinalEncoder(
                 categories=[self.config["flat_type_categories"]],
                 handle_unknown='use_encoded_value',
                 unknown_value=-1,
             ))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.config["numerical_features"]),
                ('nom', nominal_transformer, self.config["nominal_features"]),
                ('ord', ordinal_transformer, self.config["ordinal_features"]),
                ('pass', 'passthrough', self.config["passthrough_features"]),
            ],
            remainder='drop',
            n_jobs=-1,
        )
        return preprocessor

    @staticmethod
    def _convert_storey_range(storey_range: str) -> float:
        """Convert 'XX TO YY' storey string to its midpoint (e.g. '07 TO 09' → 8.0)."""
        range_values = storey_range.split(' TO ')
        return (int(range_values[0]) + int(range_values[1])) / 2                                                

    @staticmethod
    def _fill_missing_names(df: pd.DataFrame, id_column: str, name_column: str) -> pd.DataFrame:
        """Impute missing name values by looking up the ID in rows where the name is present.

        Args:
            df (pd.DataFrame): DataFrame containing both id_column and name_column.
            id_column (str): Surrogate-key column used as the lookup key.
            name_column (str): Text-name column with missing values to fill.

        Returns:
            pd.DataFrame: DataFrame with NaNs in name_column filled where possible.
        """
        missing_names = df[name_column].isna()
        name_mapping = (
            df[[id_column, name_column]]
            .dropna()
            .drop_duplicates()
            .set_index(id_column)[name_column]
            .to_dict()
        )
        df.loc[missing_names, name_column] = df.loc[missing_names, id_column].map(name_mapping)
        return df

    @staticmethod
    def _extract_lease_info(lease_str: str) -> int:
        """
        Convert lease information from a string format to total months.

        This function takes a string representing the remaining lease period, which
        may include years and months in various formats (e.g., "70 years 3 months",
        "85 years", "67"), and converts it to the total number of months.

        Args:
            lease_str (str): The remaining lease period as a string.

        Returns:
            int: The total number of months, or None if the input is NaN.
        """

        if pd.isna(lease_str):
            return None

        years_match = re.search(r'(\d+)\s*years?', lease_str)
        months_match = re.search(r'(\d+)\s*months?', lease_str)
        number_match = re.match(r'^\d+$', lease_str.strip())

        if years_match:
            years = int(years_match.group(1))
        elif number_match:  # bare integer is treated as years
            years = int(number_match.group(0))
        else:
            years = 0

        months = int(months_match.group(1)) if months_match else 0
        return years * 12 + months





