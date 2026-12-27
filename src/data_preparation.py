# Standard library imports
import logging
import re
from pathlib import Path
from typing import Any, Dict

# Related third-party imports
import pandas as pd 
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_regression
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

class DataPreparation:
    """
    A class used to clean and preprocess HDB resale prices data.

    Attributes:
    -----------
    config : Dict[str, Any]
        Configuration dictionary containing parameters for data cleaning and preprocessing.
    preprocessor : sklearn.compose.ColumnTransformer
        A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initializes the DataPreparation class with a configuration dictionary.

        Args:
        -----
        config (Dict[str, Any]): Configuration dictionary containing parameters for data cleaning and preprocessing.
        """
        self.config = config
        self.preprocessor = self._create_preprocessor() # uses the  'config.yaml' file to specify which columns undergo specific transformations. 

    def load_data(self) -> pd.DataFrame:
        """
        Load the raw dataset from the path specified in config.

        Returns:
        --------
        pd.DataFrame: The raw, unprocessed DataFrame.

        Raises:
        -------
        FileNotFoundError: If the file at config['file_path'] does not exist.
        """
        file_path = Path(self.config["file_path"])
        if not file_path.exists():
            raise FileNotFoundError(
                f"Data file not found: '{file_path}'. "
                f"Check 'file_path' in config.yaml."
            )
        df = pd.read_csv(file_path)
        logging.info(f"Loaded '{file_path}': {df.shape[0]:,} rows, {df.shape[1]} columns.")
        logging.info("Column dtypes:\n%s", df.dtypes.to_string())
        return df

    def build_selector(self):
        """
        Return an unfitted sklearn feature selector based on config, or None.

        The selector is added as a Pipeline step between the preprocessor and
        the regressor, so it operates on the already-encoded numeric matrix.

        Returns:
        --------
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
        -----
        df (pd.DataFrame): The raw DataFrame returned by load_data().

        Returns:
        --------
        Dict[str, Any]: Validation report with keys 'shape', 'missing',
            'range_violations', 'target_summary', and 'cardinality'.
        """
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

        # 4. Target sanity
        target_col = self.config["target_column"]
        if target_col in df.columns:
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
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        report["cardinality"] = {
            col: int(df[col].nunique(dropna=True)) for col in cat_cols
        }

        # --- Log human-readable summary ---
        logging.info("=== Data Validation Report ===")
        logging.info("Shape: %d rows, %d columns", report["shape"]["rows"], report["shape"]["columns"])

        if report["missing"]:
            logging.warning("Missing values detected:")
            for col, stats in report["missing"].items():
                logging.warning("  %-30s %6d missing  (%5.2f%%)", col, stats["count"], stats["pct"])
        else:
            logging.info("Missing values: none")

        if report["range_violations"]:
            logging.warning("Range violations:")
            for v in report["range_violations"]:
                logging.warning("  %-40s %6d rows (%s%%)", v["condition"], v["count"], v["pct"])
        else:
            logging.info("Range violations: none")

        if "target_summary" in report:
            ts = report["target_summary"]
            logging.info(
                "Target '%s': min=%.0f  max=%.0f  mean=%.0f  median=%.0f  "
                "zeros=%d  negatives=%d",
                target_col, ts["min"], ts["max"], ts["mean"], ts["median"],
                ts["zeros"], ts["negatives"],
            )

        logging.info("Categorical cardinality:")
        for col, n_unique in report["cardinality"].items():
            logging.info("  %-30s %d unique values", col, n_unique)

        logging.info("=== End Validation Report ===")

        if critical:
            raise ValueError(
                "Critical data quality issues found:\n"
                + "\n".join(f"  - {msg}" for msg in critical)
            )

        return report

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans the input DataFrame by performing several preprocessing steps.

        Args:
        -----
        df (pd.DataFrame): The input DataFrame containing the raw data.

        Returns:
        --------
        pd.DataFrame: The cleaned DataFrame.
        """
        df = df.copy()
        logging.info("Starting data cleaning.")

        # Removing Duplicates
        df = df.drop_duplicates()

        # Replace 'FOUR ROOM' with '4 ROOM' in the 'flat_type' column
        df['flat_type'] = df['flat_type'].replace('FOUR ROOM', '4 ROOM')

        # Absolute negative years values
        df['lease_commence_date'] = df['lease_commence_date'].abs()  
        
        # Use the .apply() method to convert the 'storey_range' column with the function
        df['storey_range'] = df['storey_range'].apply(self._convert_storey_range)

        # Fill missing values in 'town_name' column
        df = self._fill_missing_names(df, 'town_id', 'town_name')

        # Fill missing values in 'flatm_name' column
        df = self._fill_missing_names(df, 'flatm_id', 'flatm_name')

        # Drop irrelevant features
        df = df.drop(columns=['id', 'town_id', 'flatm_id'])

        # Convert 'month' column to datetime
        df['year_month'] = pd.to_datetime(df['month'], format='%Y-%m')

        # Extract year and month from the datetime object
        df['year'] = df['year_month'].dt.year
        df['month'] = df['year_month'].dt.month

        # drop year_month
        df = df.drop(columns=['year_month'])

        # Extract lease information  
        df['remaining_lease_months'] = df['remaining_lease'].apply(self._extract_lease_info) 

        # Drop the 'remaining_lease', 'block' and 'street_name' columns
        df = df.drop(columns=['remaining_lease','block', 'street_name'])

        logging.info("Data cleaning completed.")
        return df
    
    def _create_preprocessor(self) -> ColumnTransformer:
        """
        Creates a preprocessor pipeline for transforming numerical, nominal, and ordinal features.

        Returns:
        --------
        sklearn.compose.ColumnTransformer: A ColumnTransformer object for preprocessing the data.
        """
    
        # Create a numerical transformer pipeline
        numerical_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])

        # Create a nominal transformer pipeline
        nominal_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        # Create an ordinal transformer pipeline
        ordinal_transformer = Pipeline(steps=[
            ('ordinal', 
             OrdinalEncoder(
                 categories=[self.config["flat_type_categories"]],
                 handle_unknown='use_encoded_value', 
                 unknown_value=-1,
                 ),
                 )  
        ]
        )

        # Combine transformers into a single ColumnTransformer
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.config["numerical_features"]),
                ('nom', nominal_transformer, self.config["nominal_features"]),
                ('ord', ordinal_transformer, self.config["ordinal_features"]),
                ('pass', 'passthrough', self.config["passthrough_features"]) # Pass through the storey_range feature without transformation
            ],
            remainder='drop',
            n_jobs=-1
        )
        return preprocessor

    @staticmethod
    # Function to convert storey_range to ordinal scale by taking the average of the range
    def _convert_storey_range(storey_range: str) -> float:
        """
        Converts a storey range string into its average numerical value.
        
        The function takes a storey range in the format 'XX TO YY', splits it into two parts,
        converts these parts to integers, and returns the average of these integers.
        
        Args:
            storey_range (str): A string representing a range of storeys, in the format 'XX TO YY'.
            
        Returns:
            float: The average value of the two storeys in the range.
            
        Example:
            convert_storey_range('07 TO 09') -> 8.0
        """
        range_values = storey_range.split(' TO ')
        return (int(range_values[0]) + int(range_values[1])) / 2                                                

    @staticmethod
    def _fill_missing_names(df: pd.DataFrame, id_column: str, name_column: str) -> pd.DataFrame:
        """
        Fills missing values in the 'name_column' using the 'id_column'.

        Args (Arguments):
            df (pd.DataFrame): The DataFrame containing the columns to be filled.
            id_column (str): The name of the column containing the IDs.
            name_column (str): The name of the column containing the names to be filled.

        Returns:
            pd.DataFrame: The DataFrame with missing values in 'name_column' filled.
        """
        # Identify missing values in the 'name_column'
        missing_names = df[name_column].isna()

        # Create a dictionary mapping 'id_column' to 'name_column'
        name_mapping = (
            df[[id_column, name_column]]
            .dropna().
            drop_duplicates().
            set_index(id_column)[name_column]
            .to_dict()
        )

        # Fill missing 'name_column' using the mapping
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
        
        # Regular expression to extract years and months
        years_match = re.search(r'(\d+)\s*years?', lease_str)
        months_match = re.search(r'(\d+)\s*months?', lease_str)
        number_match = re.match(r'^\d+$', lease_str.strip())
        
        if years_match:
            years = int(years_match.group(1))
        elif number_match:  # If only a number is present, assume it's in years
            years = int(number_match.group(0))
        else:
            years = 0
            
        months = int(months_match.group(1)) if months_match else 0
        
        # Convert the total lease period to months
        total_months = years * 12 + months
        return total_months









